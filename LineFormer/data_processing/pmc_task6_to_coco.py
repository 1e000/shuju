import copy
from pathlib import Path
import cv2
import json
import numpy as np

import pycocotools.mask as mask_util
from bresenham import bresenham


def padd_square(img, desired_size, padd_color=255):
    if padd_color == 255 and img.ndim == 3:
        padd_color = [255, 255, 255]
    size = img.shape[:2]
    delta_w = desired_size - size[1]
    delta_h = desired_size - size[0]
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    new_img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=padd_color
    )
    return new_img, (left, top)


def resize_keep_ar(image, width=None, height=None, inter=cv2.INTER_AREA):
    dim = None
    (h, w) = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=inter)


def resize_image(img, max_size=512, padd=True):
    clean_img = img
    tx_crop, ty_crop = 0, 0
    sx, sy = 1, 1
    tx_padd, ty_padd = 0, 0
    h_cropped, w_cropped = clean_img.shape[:2]
    if max_size:
        if clean_img.shape[0] > clean_img.shape[1]:
            clean_img = resize_keep_ar(clean_img, height=max_size)
        else:
            clean_img = resize_keep_ar(clean_img, width=max_size)
        sx, sy = float(clean_img.shape[1]) / w_cropped, float(clean_img.shape[0]) / h_cropped
    if padd:
        clean_img, (tx_padd, ty_padd) = padd_square(clean_img, max_size)
    transformation = (sx, sy, tx_crop, ty_crop, tx_padd, ty_padd)
    return clean_img, transformation


def transform_line_data(lines_data, transformation):
    lines_data = copy.deepcopy(lines_data)
    (sx, sy, tx_crop, ty_crop, tx_padd, ty_padd) = transformation

    def _tx(x):
        return int((x - tx_crop) * sx + tx_padd)

    def _ty(y):
        return int((y - ty_crop) * sy + ty_padd)

    for ln in lines_data:
        for pt in ln:
            pt['x'] = _tx(pt['x'])
            pt['y'] = _ty(pt['y'])
    return lines_data


def get_lines(ln_data):
    pt = []
    ipt = []
    for ln in ln_data:
        ptl = []
        iptl = []
        for ix, pt_ in enumerate(ln):
            px = pt_['x']; py = pt_['y']
            ptl.append([px, py])
            if ix > 0:
                ppx, ppy = ln[ix - 1]['x'], ln[ix - 1]['y']
                iptl.append(bresenham(ppx, ppy, px, py))
        pt.append(ptl)
        ipt.append(iptl)
    return pt, ipt


def get_inst_masks_bin(img_h, img_w, ln_data, thickness=1):
    _, all_ipoints = get_lines(ln_data)
    all_inst_masks = []
    for l_ in all_ipoints:
        l_all_pts = [pt for pt_set in l_ for pt in pt_set]
        inst_mask = np.zeros((img_w, img_h))
        for (x, y) in l_all_pts:
            x = min(max(0, x), img_w - 1)
            y = min(max(0, y), img_h - 1)
            inst_mask[int(x), int(y)] = 1
        if thickness > 1:
            inst_mask = cv2.dilate(
                inst_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (thickness, thickness))
            )
        all_inst_masks.append(inst_mask.T)
    return all_inst_masks


def read_pmc_task6_lines(json_path: Path):
    with json_path.open('r', encoding='utf-8') as f:
        annot = json.load(f)
    # expect task6.output.visual elements.lines
    return annot['task6']['output']['visual elements']['lines']


def convert_dir(pmc_dir: Path, img_exts=(".jpg", ".png"), out_root: Path = None, line_thickness: int = 3):
    if out_root is None:
        out_root = pmc_dir / 'coco_from_csv'
    train_img_dir = out_root / 'coco' / 'train_images'
    val_img_dir = out_root / 'coco' / 'val_images'
    ann_dir = out_root / 'coco' / 'annotations'
    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    # pair images and jsons by stem
    imgs = {p.stem: p for p in pmc_dir.iterdir() if p.suffix.lower() in img_exts}
    jsons = {p.stem: p for p in pmc_dir.iterdir() if p.suffix.lower() == '.json'}
    names = sorted(set(imgs.keys()) & set(jsons.keys()))

    images = []
    annotations = []
    ann_id = 1
    for idx, name in enumerate(names):
        img_path = imgs[name]
        json_path = jsons[name]
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

        clean_img, transformation = resize_image(img, max_size=512, padd=True)
        h, w = clean_img.shape[:2]

        lines_point_data = read_pmc_task6_lines(json_path)
        lines_point_data = transform_line_data(lines_point_data, transformation)
        line_masks = get_inst_masks_bin(h, w, lines_point_data, line_thickness)

        # save to both train and val for small demo; you can split later
        out_name = f"{name}.png"
        cv2.imwrite(str(train_img_dir / out_name), cv2.cvtColor(clean_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(val_img_dir / out_name), cv2.cvtColor(clean_img, cv2.COLOR_RGB2BGR))

        img_info = dict(id=idx, file_name=out_name, height=h, width=w)
        images.append(img_info)

        for mask in line_masks:
            segment_mask = mask > 0
            rle_mask = mask_util.encode(np.array(segment_mask[:, :, np.newaxis], order='F', dtype='uint8'))[0]
            rle_mask['counts'] = rle_mask['counts'].decode()
            annotations.append({
                'id': ann_id,
                'image_id': img_info['id'],
                'category_id': 1,
                'iscrowd': 0,
                'bbox': [1, 2, 3, 4],
                'area': 10,
                'segmentation': rle_mask
            })
            ann_id += 1

    categories = [{
        'supercategory': 'foreground',
        'color': [220, 20, 60],
        'isthing': 1,
        'id': 1,
        'name': 'line'
    }]

    coco = dict(images=images, annotations=annotations, categories=categories)
    with (ann_dir / 'train_coco_annot.json').open('w', encoding='utf-8') as f:
        json.dump(coco, f)
    with (ann_dir / 'val_coco_annot.json').open('w', encoding='utf-8') as f:
        json.dump(coco, f)

    return out_root


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Convert PMC/task6 JSONs + images to COCO for LineFormer training')
    parser.add_argument('pmc_dir', type=str, help='Directory containing images and PMC/task6 JSONs')
    parser.add_argument('--out-root', type=str, default=None, help='Output root directory')
    parser.add_argument('--thickness', type=int, default=3, help='Line thickness for masks')
    args = parser.parse_args()
    out_root = convert_dir(Path(args.pmc_dir), out_root=Path(args.out_root) if args.out_root else None, line_thickness=args.thickness)
    print(f'COCO dataset written under: {out_root}/coco')




