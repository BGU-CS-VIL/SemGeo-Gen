"""Writers for the SPair-71k annotation format (so generated data plugs into SPair loaders)."""
import os


def image_annotation(filename, img_w, img_h, category, bbox, kps_2d):
    """ImageAnnotation dict; kps_2d maps slot id (0..29) -> [x, y]."""
    kps = {str(i): ([round(float(kps_2d[i][0]), 2), round(float(kps_2d[i][1]), 2)]
                    if i in kps_2d else None) for i in range(30)}
    return {"filename": filename, "src_database": "Synthetic",
            "src_annotation": "3D Correspondences", "src_image": "rendered",
            "image_width": img_w, "image_height": img_h, "image_depth": 3,
            "category": category, "pose": "Unspecified", "truncated": 0, "occluded": 0,
            "difficult": 0, "bndbox": bbox, "kps": kps}


def pair_annotation(pair_id, src_imname, trg_imname, src_imsize, trg_imsize, src_bbox,
                    trg_bbox, category, src_kps, trg_kps, kps_ids):
    return {"pair_id": pair_id,
            "filename": f"{pair_id:06d}-{src_imname[:-4]}-{trg_imname[:-4]}:{category}",
            "src_imname": src_imname, "trg_imname": trg_imname,
            "src_imsize": list(src_imsize), "trg_imsize": list(trg_imsize),
            "src_bndbox": src_bbox, "trg_bndbox": trg_bbox, "category": category,
            "src_pose": "Unspecified", "trg_pose": "Unspecified",
            "src_kps": src_kps, "trg_kps": trg_kps, "kps_ids": kps_ids,
            "mirror": 0, "viewpoint_variation": 1, "scale_variation": 0,
            "truncation": 0, "occlusion": 0}


def next_pair_id(spair_root, start_from=100001):
    """First free pair id (generated pairs never collide with real SPair-71k ids)."""
    max_id = start_from - 1
    for split in ('trn', 'val', 'test'):
        d = os.path.join(spair_root, 'PairAnnotation', split)
        if os.path.isdir(d):
            for f in os.listdir(d):
                try:
                    max_id = max(max_id, int(f.split('-')[0]))
                except ValueError:
                    pass
    return max_id + 1
