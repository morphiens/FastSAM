import logging
import os
import sys
from itertools import count
from pickletools import uint8

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image

from fastsam.utils import image_to_np_ndarray

class FastSAMPrompt:
    def __init__(self, image, results, device='cuda'):
        if isinstance(image, str) or isinstance(image, Image.Image):
            image = image_to_np_ndarray(image)
        self.device = device
        self.results = results
        self.img = image

    def _segment_image(self, image, bbox):
        if isinstance(image, Image.Image):
            image_array = np.array(image)
        else:
            image_array = image
        segmented_image_array = np.zeros_like(image_array)
        x1, y1, x2, y2 = bbox
        segmented_image_array[y1:y2, x1:x2] = image_array[y1:y2, x1:x2]
        segmented_image = Image.fromarray(segmented_image_array)
        black_image = Image.new('RGB', image.size, (255, 255, 255))
        # transparency_mask = np.zeros_like((), dtype=np.uint8)
        transparency_mask = np.zeros((image_array.shape[0], image_array.shape[1]), dtype=np.uint8)
        transparency_mask[y1:y2, x1:x2] = 255
        transparency_mask_image = Image.fromarray(transparency_mask, mode='L')
        black_image.paste(segmented_image, mask=transparency_mask_image)
        return black_image

    def _format_results(self, result, filter=0):
        annotations = []
        n = len(result.masks.data)
        for i in range(n):
            annotation = {}
            mask = result.masks.data[i] == 1.0

            if torch.sum(mask) < filter:
                continue
            annotation['id'] = i
            annotation['segmentation'] = mask.cpu().numpy()
            annotation['bbox'] = result.boxes.data[i]
            annotation['score'] = result.boxes.conf[i]
            annotation['area'] = annotation['segmentation'].sum()
            annotations.append(annotation)
        return annotations

    def filter_masks(self, annotations):  # filte the overlap mask
        annotations.sort(key=lambda x: x['area'], reverse=True)
        to_remove = set()
        for i in range(0, len(annotations)):
            a = annotations[i]
            for j in range(i + 1, len(annotations)):
                b = annotations[j]
                if i != j and j not in to_remove:
                    # check if
                    if b['area'] < a['area']:
                        if (a['segmentation'] & b['segmentation']).sum() / b['segmentation'].sum() > 0.8:
                            to_remove.add(j)

        return [a for i, a in enumerate(annotations) if i not in to_remove], to_remove

    def _get_bbox_from_mask(self, mask):
        mask = mask.astype(np.uint8)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) <= 0:
            return [0, 0, 0, 0]
        x1, y1, w, h = cv2.boundingRect(contours[0])
        x2, y2 = x1 + w, y1 + h
        if len(contours) > 1:
            for b in contours:
                x_t, y_t, w_t, h_t = cv2.boundingRect(b)
                # Merge multiple bounding boxes into one.
                x1 = min(x1, x_t)
                y1 = min(y1, y_t)
                x2 = max(x2, x_t + w_t)
                y2 = max(y2, y_t + h_t)
            h = y2 - y1
            w = x2 - x1
        return [x1, y1, x2, y2]

    def plot_to_result(self,
                       annotations,
                       bboxes=None,
                       points=None,
                       point_label=None,
                       mask_random_color=True,
                       better_quality=True,
                       retina=False,
                       withContours=True) -> np.ndarray:
        if isinstance(annotations[0], dict):
            annotations = [annotation['segmentation'] for annotation in annotations]
        image = self.img
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_h = image.shape[0]
        original_w = image.shape[1]
        if sys.platform == "darwin":
            plt.switch_backend("TkAgg")
        plt.figure(figsize=(original_w / 100, original_h / 100))
        # Add subplot with no margin.
        plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.margins(0, 0)
        plt.gca().xaxis.set_major_locator(plt.NullLocator())
        plt.gca().yaxis.set_major_locator(plt.NullLocator())

        plt.imshow(image)
        if better_quality:
            if isinstance(annotations[0], torch.Tensor):
                annotations = np.array(annotations.cpu())
            for i, mask in enumerate(annotations):
                mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                annotations[i] = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((8, 8), np.uint8))
        if self.device == 'cpu':
            annotations = np.array(annotations)
            self.fast_show_mask(
                annotations,
                plt.gca(),
                random_color=mask_random_color,
                bboxes=bboxes,
                points=points,
                pointlabel=point_label,
                retinamask=retina,
                target_height=original_h,
                target_width=original_w,
            )
        else:
            if isinstance(annotations[0], np.ndarray):
                annotations = torch.from_numpy(annotations)
            self.fast_show_mask_gpu(
                annotations,
                plt.gca(),
                random_color=mask_random_color,
                bboxes=bboxes,
                points=points,
                pointlabel=point_label,
                retinamask=retina,
                target_height=original_h,
                target_width=original_w,
            )
        if isinstance(annotations, torch.Tensor):
            annotations = annotations.cpu().numpy()
        if withContours:
            contour_all = []
            temp = np.zeros((original_h, original_w, 1))
            for i, mask in enumerate(annotations):
                if type(mask) == dict:
                    mask = mask['segmentation']
                annotation = mask.astype(np.uint8)
                if not retina:
                    annotation = cv2.resize(
                        annotation,
                        (original_w, original_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                contours, hierarchy = cv2.findContours(annotation, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    contour_all.append(contour)
            cv2.drawContours(temp, contour_all, -1, (255, 255, 255), 2)
            color = np.array([0 / 255, 0 / 255, 255 / 255, 0.8])
            contour_mask = temp / 255 * color.reshape(1, 1, -1)
            plt.imshow(contour_mask)

        plt.axis('off')
        fig = plt.gcf()
        plt.draw()

        try:
            buf = fig.canvas.tostring_rgb()
        except AttributeError:
            fig.canvas.draw()
            buf = fig.canvas.tostring_rgb()
        cols, rows = fig.canvas.get_width_height()
        img_array = np.frombuffer(buf, dtype=np.uint8).reshape(rows, cols, 3)
        result = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        plt.close()
        return result

    # Remark for refactoring: IMO a function should do one thing only, storing the image and plotting should be seperated and do not necessarily need to be class functions but standalone utility functions that the user can chain in his scripts to have more fine-grained control.
    def plot(self,
             annotations,
             output_path,
             bboxes=None,
             points=None,
             point_label=None,
             mask_random_color=True,
             better_quality=True,
             retina=False,
             withContours=True):
        if len(annotations) == 0:
            return None
        result = self.plot_to_result(
            annotations,
            bboxes,
            points,
            point_label,
            mask_random_color,
            better_quality,
            retina,
            withContours,
        )

        path = os.path.dirname(os.path.abspath(output_path))
        if not os.path.exists(path):
            os.makedirs(path)
        result = result[:, :, ::-1]
        cv2.imwrite(output_path, result)

    #   CPU post process
    def fast_show_mask(
            self,
            annotation,
            ax,
            random_color=False,
            bboxes=None,
            points=None,
            pointlabel=None,
            retinamask=True,
            target_height=960,
            target_width=960,
    ):
        msak_sum = annotation.shape[0]
        height = annotation.shape[1]
        weight = annotation.shape[2]
        #Sort annotations based on area.
        areas = np.sum(annotation, axis=(1, 2))
        sorted_indices = np.argsort(areas)
        annotation = annotation[sorted_indices]

        index = (annotation != 0).argmax(axis=0)
        if random_color:
            color = np.random.random((msak_sum, 1, 1, 3))
        else:
            color = np.ones((msak_sum, 1, 1, 3)) * np.array([30 / 255, 144 / 255, 255 / 255])
        transparency = np.ones((msak_sum, 1, 1, 1)) * 0.6
        visual = np.concatenate([color, transparency], axis=-1)
        mask_image = np.expand_dims(annotation, -1) * visual

        show = np.zeros((height, weight, 4))
        h_indices, w_indices = np.meshgrid(np.arange(height), np.arange(weight), indexing='ij')
        indices = (index[h_indices, w_indices], h_indices, w_indices, slice(None))
        # Use vectorized indexing to update the values of 'show'.
        show[h_indices, w_indices, :] = mask_image[indices]
        if bboxes is not None:
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor='b', linewidth=1))
        # draw point
        if points is not None:
            plt.scatter(
                [point[0] for i, point in enumerate(points) if pointlabel[i] == 1],
                [point[1] for i, point in enumerate(points) if pointlabel[i] == 1],
                s=20,
                c='y',
            )
            plt.scatter(
                [point[0] for i, point in enumerate(points) if pointlabel[i] == 0],
                [point[1] for i, point in enumerate(points) if pointlabel[i] == 0],
                s=20,
                c='m',
            )

        if not retinamask:
            show = cv2.resize(show, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
        ax.imshow(show)

    def fast_show_mask_gpu(
            self,
            annotation,
            ax,
            random_color=False,
            bboxes=None,
            points=None,
            pointlabel=None,
            retinamask=True,
            target_height=960,
            target_width=960,
    ):
        msak_sum = annotation.shape[0]
        height = annotation.shape[1]
        weight = annotation.shape[2]
        areas = torch.sum(annotation, dim=(1, 2))
        sorted_indices = torch.argsort(areas, descending=False)
        annotation = annotation[sorted_indices]
        # Find the index of the first non-zero value at each position.
        index = (annotation != 0).to(torch.long).argmax(dim=0)
        if random_color:
            color = torch.rand((msak_sum, 1, 1, 3)).to(annotation.device)
        else:
            color = torch.ones((msak_sum, 1, 1, 3)).to(annotation.device) * torch.tensor([
                30 / 255, 144 / 255, 255 / 255]).to(annotation.device)
        transparency = torch.ones((msak_sum, 1, 1, 1)).to(annotation.device) * 0.6
        visual = torch.cat([color, transparency], dim=-1)
        mask_image = torch.unsqueeze(annotation, -1) * visual
        # Select data according to the index. The index indicates which batch's data to choose at each position, converting the mask_image into a single batch form.
        show = torch.zeros((height, weight, 4)).to(annotation.device)
        try:
            h_indices, w_indices = torch.meshgrid(torch.arange(height), torch.arange(weight), indexing='ij')
        except:
            h_indices, w_indices = torch.meshgrid(torch.arange(height), torch.arange(weight))
        indices = (index[h_indices, w_indices], h_indices, w_indices, slice(None))
        # Use vectorized indexing to update the values of 'show'.
        show[h_indices, w_indices, :] = mask_image[indices]
        show_cpu = show.cpu().numpy()
        if bboxes is not None:
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor='b', linewidth=1))
        # draw point
        if points is not None:
            plt.scatter(
                [point[0] for i, point in enumerate(points) if pointlabel[i] == 1],
                [point[1] for i, point in enumerate(points) if pointlabel[i] == 1],
                s=20,
                c='y',
            )
            plt.scatter(
                [point[0] for i, point in enumerate(points) if pointlabel[i] == 0],
                [point[1] for i, point in enumerate(points) if pointlabel[i] == 0],
                s=20,
                c='m',
            )
        if not retinamask:
            show_cpu = cv2.resize(show_cpu, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
        ax.imshow(show_cpu)

    # clip
    @torch.no_grad()
    def retrieve(self, model, preprocess, elements, search_text: str, device) -> int:
        preprocessed_images = [preprocess(image).to(device) for image in elements]
        try:
            import clip  # for linear_assignment

        except (ImportError, AssertionError, AttributeError):
            from ultralytics.yolo.utils.checks import check_requirements

            check_requirements('git+https://github.com/openai/CLIP.git')  # required before installing lap from source
            import clip

        tokenized_text = clip.tokenize([search_text]).to(device)
        stacked_images = torch.stack(preprocessed_images)
        image_features = model.encode_image(stacked_images)
        text_features = model.encode_text(tokenized_text)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        probs = 100.0 * image_features @ text_features.T
        return probs[:, 0].softmax(dim=0)

    def _crop_image(self, format_results):

        image = Image.fromarray(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
        ori_w, ori_h = image.size
        annotations = format_results
        mask_h, mask_w = annotations[0]['segmentation'].shape
        if ori_w != mask_w or ori_h != mask_h:
            image = image.resize((mask_w, mask_h))
        cropped_boxes = []
        cropped_images = []
        not_crop = []
        filter_id = []
        # annotations, _ = filter_masks(annotations)
        # filter_id = list(_)
        for _, mask in enumerate(annotations):
            if np.sum(mask['segmentation']) <= 100:
                filter_id.append(_)
                continue
            bbox = self._get_bbox_from_mask(mask['segmentation'])  # mask 的 bbox
            cropped_boxes.append(self._segment_image(image, bbox))
            # cropped_boxes.append(segment_image(image,mask["segmentation"]))
            cropped_images.append(bbox)  # Save the bounding box of the cropped image.

        return cropped_boxes, cropped_images, not_crop, filter_id, annotations

    def box_prompt(self, bbox=None, bboxes=None):
        if self.results == None:
            return []
        assert bbox or bboxes
        if bboxes is None:
            bboxes = [bbox]
        max_iou_index = []
        for bbox in bboxes:
            assert (bbox[2] != 0 and bbox[3] != 0)
            masks = self.results[0].masks.data
            target_height = self.img.shape[0]
            target_width = self.img.shape[1]
            h = masks.shape[1]
            w = masks.shape[2]
            if h != target_height or w != target_width:
                bbox = [
                    int(bbox[0] * w / target_width),
                    int(bbox[1] * h / target_height),
                    int(bbox[2] * w / target_width),
                    int(bbox[3] * h / target_height), ]
            bbox[0] = round(bbox[0]) if round(bbox[0]) > 0 else 0
            bbox[1] = round(bbox[1]) if round(bbox[1]) > 0 else 0
            bbox[2] = round(bbox[2]) if round(bbox[2]) < w else w
            bbox[3] = round(bbox[3]) if round(bbox[3]) < h else h

            # IoUs = torch.zeros(len(masks), dtype=torch.float32)
            bbox_area = (bbox[3] - bbox[1]) * (bbox[2] - bbox[0])

            masks_area = torch.sum(masks[:, bbox[1]:bbox[3], bbox[0]:bbox[2]], dim=(1, 2))
            orig_masks_area = torch.sum(masks, dim=(1, 2))

            union = bbox_area + orig_masks_area - masks_area
            IoUs = masks_area / union
            max_iou_index.append(int(torch.argmax(IoUs)))
        max_iou_index = list(set(max_iou_index))
        return np.array(masks[max_iou_index].cpu().numpy())

    def get_masks(self):
        if self.results == None:
            return []
        if getattr(self, 'expanded_masks', None):
            return self.expanded_masks
        masks = self._format_results(self.results[0], 0)
        masks = sorted(masks, key=lambda x: x.get('area', 0), reverse=True)
        return masks

    @staticmethod
    def _split_segmentation_into_blobs(segmentation):
        mask_u8 = np.asarray(segmentation).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(mask_u8)
        if num_labels <= 2:
            return [np.asarray(segmentation, dtype=bool)]
        blobs = []
        for label in range(1, num_labels):
            blob = labels == label
            if np.any(blob):
                blobs.append(blob)
        return blobs if blobs else [np.asarray(segmentation, dtype=bool)]

    def _expand_masks_for_blobs(self, masks, split_multi_blob_masks):
        if not split_multi_blob_masks:
            self.expanded_masks = None
            return masks

        expanded = []
        for i, annotation in enumerate(masks):
            if isinstance(annotation, dict):
                seg = annotation['segmentation']
                base = dict(annotation)
            else:
                seg = annotation
                base = {'segmentation': seg}
            blobs = self._split_segmentation_into_blobs(seg)
            parent_id = base.get('id', i)
            for blob_idx, blob in enumerate(blobs):
                entry = dict(base)
                entry['segmentation'] = blob
                entry['area'] = int(blob.sum())
                if len(blobs) > 1:
                    entry['id'] = f"{parent_id}_b{blob_idx}"
                    entry['parent_mask_index'] = i
                    entry['blob_index'] = blob_idx
                    entry['blob_count'] = len(blobs)
                expanded.append(entry)

        expanded.sort(key=lambda x: x['area'], reverse=True)
        self.expanded_masks = expanded
        return expanded

    def point_prompt(self, points, pointlabel):  # numpy
        if self.results == None:
            return []
        masks = self._format_results(self.results[0], 0)
        target_height = self.img.shape[0]
        target_width = self.img.shape[1]
        h = masks[0]['segmentation'].shape[0]
        w = masks[0]['segmentation'].shape[1]
        if h != target_height or w != target_width:
            points = [[int(point[0] * w / target_width), int(point[1] * h / target_height)] for point in points]
        onemask = np.zeros((h, w))
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)
        for i, annotation in enumerate(masks):
            if type(annotation) == dict:
                mask = annotation['segmentation']
                mask_id = annotation.get('id', i)
            else:
                mask = annotation
                mask_id = i
            for i, point in enumerate(points):
                if mask[point[1], point[0]] == 1 and pointlabel[i] == 1:
                    onemask[mask] = 1
                if mask[point[1], point[0]] == 1 and pointlabel[i] == 0:
                    onemask[mask] = 0
        onemask = onemask >= 1
        return np.array([onemask])

    def point_prompt_mask(self, foreground=None, blade_edge_mask=None,
                          sure_bg_mask=None,
                          sure_fg_mask=None,
                          conf=None, debug_name="",
                          no_touching_boundary=False,
                          no_close_to_boundary=True,
                          check_no_touching_top=False,
                          percent_cover_for_fg_mask_to_consider_valid=10,
                          split_multi_blob_masks=False,
                          max_top_row_px=None):  # numpy
        if self.results is None:
            return False, None, None
        is_bad_reason = None
        masks = self._format_results(self.results[0], 0)
        h = masks[0]['segmentation'].shape[0]
        w = masks[0]['segmentation'].shape[1]
        onemask = np.zeros((h, w)).astype(np.uint8)
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)
        masks = self._expand_masks_for_blobs(masks, split_multi_blob_masks)
        valid_masks = []
        selected_masks = []
        self.mask_filter_decisions = {}

        def _set_decision(idx, mask_id, entry):
            self.mask_filter_decisions[idx] = entry
            if mask_id is not None:
                self.mask_filter_decisions[mask_id] = entry

        def _reject_mask(idx, reason, mask_id=None):
            _set_decision(idx, mask_id, {"status": "REJECTED", "reason": reason})

        for i, annotation in enumerate(masks):
            if type(annotation) == dict:
                mask = annotation['segmentation']
                mask_id = annotation.get('id', i)
            else:
                mask = annotation
                mask_id = i

            mask_b = np.asarray(mask, dtype=bool)

            blob_suffix = ""
            if isinstance(annotation, dict) and annotation.get('blob_count', 1) > 1:
                blob_suffix = (
                    f" blob {annotation['blob_index'] + 1}/{annotation['blob_count']}"
                    f" (sam #{annotation['parent_mask_index']})"
                )
            tag = f"Mask {i}/{len(masks)}{blob_suffix}"
            # Same ratios as the old full-frame this_mask tests, on the boolean mask.
            nonzero_left = float(np.count_nonzero(mask_b[:, 0])) / h
            nonzero_right = float(np.count_nonzero(mask_b[:, -1])) / h
            nonzero_top = float(np.count_nonzero(mask_b[0, :])) / w
            nonzero_bottom = float(np.count_nonzero(mask_b[-1, :])) / w
            logging.debug(f"[{tag}] boundary: top={nonzero_top:.2f} bottom={nonzero_bottom:.2f} "
                         f"left={nonzero_left:.2f} right={nonzero_right:.2f}")

            if no_close_to_boundary:
                if nonzero_left > 0.7 or nonzero_right > 0.7:
                    reason = (f"close to L/R boundary "
                              f"(left={nonzero_left:.2f}, right={nonzero_right:.2f}, thresh=0.7)")
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue
                if nonzero_top > 0.95 or nonzero_bottom > 0.95:
                    reason = (f"close to T/B boundary "
                              f"(top={nonzero_top:.2f}, bottom={nonzero_bottom:.2f}, thresh=0.95)")
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue

            if no_touching_boundary:
                if nonzero_top > 0 or nonzero_bottom > 0 or nonzero_left > 0 or nonzero_right > 0:
                    reason = (f"touches boundary "
                              f"(top={nonzero_top:.2f}, bottom={nonzero_bottom:.2f}, "
                              f"left={nonzero_left:.2f}, right={nonzero_right:.2f})")
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue

            if max_top_row_px is not None:
                rows = np.flatnonzero(mask_b.any(axis=1))
                if rows.size and rows[0] > max_top_row_px:
                    reason = f"starts too far below image top (top_row={rows[0]}px, max={max_top_row_px}px)"
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue

            if blade_edge_mask is not None:
                bld_white_percent = (
                    np.count_nonzero(mask_b & (np.asarray(blade_edge_mask) > 0))
                    / (cv2.countNonZero(blade_edge_mask) + 0.0001)
                )
                if bld_white_percent < 0.5:
                    reason = f"low blade overlap (blade_pct={bld_white_percent * 100:.2f}%, thresh=50%)"
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue

            if sure_bg_mask is not None:
                bld_white_percent = (
                    np.count_nonzero(mask_b & (np.asarray(sure_bg_mask) > 0))
                    / (cv2.countNonZero(sure_bg_mask) + 0.0001)
                )
                if bld_white_percent > 0:
                    reason = f"overlaps sure-BG mask (bg_overlap_pct={bld_white_percent * 100:.2f}%)"
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue

            if sure_fg_mask is not None:
                fg_percent = (
                    np.count_nonzero(mask_b & (np.asarray(sure_fg_mask) > 0))
                    / (cv2.countNonZero(sure_fg_mask) + 0.0001)
                )
                fg_thresh = percent_cover_for_fg_mask_to_consider_valid / 100.0
                if fg_percent <= fg_thresh:
                    reason = (
                        f"insufficient FG coverage (fg_pct={fg_percent * 100:.2f}%, "
                        f"thresh={percent_cover_for_fg_mask_to_consider_valid}%)"
                    )
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue
                logging.debug(f"[  PASSED] {tag}: FG coverage check (fg_pct={fg_percent * 100:.2f}%)")

            if foreground is not None:
                area = int(np.count_nonzero(mask_b))
                ovap = int(100 * (
                    np.count_nonzero(mask_b & (np.asarray(foreground) > 0))
                    / (area + 0.00001)
                ))
                if ovap <= 15:
                    reason = f"low foreground overlap (ovap={ovap}%, thresh=15%)"
                    _reject_mask(i, reason, mask_id)
                    logging.debug(f"[REJECTED] {tag}: {reason}")
                    continue

            accept_reason = "passed all filters"
            if sure_fg_mask is not None:
                accept_reason += f" (fg_pct={fg_percent * 100:.2f}%)"
            if foreground is not None:
                accept_reason += f" (ovap={ovap}%)"
            valid_masks.append(i)
            _set_decision(i, mask_id, {"status": "ACCEPTED", "reason": accept_reason})
            logging.debug(f"[ACCEPTED] {tag}")

        scores = [m.get('score', 0) for i, m in enumerate(masks) if i in valid_masks]
        adaptive_score = 0
        if len(scores) > 1:
            adaptive_score = float(min(scores) + (max(scores) - min(scores)) * 0.0)
        logging.debug(f"valid_masks {debug_name} {valid_masks} {[round(float(a), 2) for a in scores]} {adaptive_score}")
        for i, annotation in enumerate(masks):
            if type(annotation) == dict:
                mask = annotation['segmentation']
                mask_id = annotation.get('id', i)
            else:
                mask = annotation
                mask_id = i
            if i not in valid_masks:
                continue
            score = annotation.get('score', 0)
            if score >= adaptive_score:
                selected_masks.append(i)
                onemask[mask] = 255
                _set_decision(i, mask_id, {
                    "status": "SELECTED",
                    "reason": f"score={score:.2f} >= adaptive={adaptive_score:.2f}; "
                              f"{self.mask_filter_decisions[i]['reason']}",
                })
            else:
                _set_decision(i, mask_id, {
                    "status": "REJECTED",
                    "reason": f"score={score:.2f} < adaptive={adaptive_score:.2f}",
                })

        if check_no_touching_top:
            top_row = -1
            for row in range(h):
                top_white_pixels = np.where(onemask[row, :] > 0)[0]  # Indices of white pixels in the row
                if len(top_white_pixels) > 10:
                    top_row = row
                    break

            bbox_onemask = self._get_bbox_from_mask(onemask)
            bbox_area_onemask = (bbox_onemask[3] - bbox_onemask[1]) * (bbox_onemask[2] - bbox_onemask[0])

            if top_row != -1 and bbox_area_onemask > 0:
                for i, annotation in enumerate(masks):
                    if i in selected_masks:
                        continue
                    mask = annotation['segmentation'] if isinstance(annotation, dict) else annotation
                    bbox = self._get_bbox_from_mask(mask)
                    bbox_area = (bbox[3] - bbox[1]) * (bbox[2] - bbox[0])
                    area_ratio = abs(bbox_area - bbox_area_onemask) / max(bbox_area, bbox_area_onemask)
                    if area_ratio <= 0.1:
                        mask_boundary = np.where(mask > 0)  # Extract boundary of the mask
                        if mask_boundary[0].size > 0:
                            mask_cropped = mask[top_row:top_row + 1, :].astype(np.uint8)
                            onemask_cropped = onemask[top_row:top_row + 1, :].astype(np.uint8)
                            intersection = cv2.bitwise_and(mask_cropped, onemask_cropped)
                            if np.count_nonzero(intersection) > 0:
                                logging.debug(f"Mask {i} overlaps with top region.")
                                is_bad_reason = "Top overlaps with different similar shaped mask"
                                break

        is_good = is_bad_reason is None
        return is_good, is_bad_reason, onemask

    def text_prompt(self, text):
        if self.results == None:
            return []
        format_results = self._format_results(self.results[0], 0)
        cropped_boxes, cropped_images, not_crop, filter_id, annotations = self._crop_image(format_results)
        clip_model, preprocess = clip.load('ViT-B/32', device=self.device)
        scores = self.retrieve(clip_model, preprocess, cropped_boxes, text, device=self.device)
        max_idx = scores.argsort()
        max_idx = max_idx[-1]
        max_idx += sum(np.array(filter_id) <= int(max_idx))
        return np.array([annotations[max_idx]['segmentation']])

    def everything_prompt(self):
        if self.results == None:
            return []
        return self.results[0].masks.data
