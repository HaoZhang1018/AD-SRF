import mmcv
import numpy as np
import os.path as osp
from mmseg.datasets.builder import DATASETS
from mmseg.datasets.custom import CustomDataset as MMSegCustomDataset
from PIL import Image
from .base import CustomDataset, EnhanceDataset

def get_class_colors():
    pattale = [
        [0, 0, 0],         
        [179, 228, 228],   
        [181, 57, 133],    
        [67, 162, 177],    
        [200, 178, 50],   
        [132, 45, 199],    
        [66, 172, 84],     
        [179, 73, 79],     
        [76, 99, 166],     
        [66, 121, 253],    
        [137, 165, 91],    
        [155, 97, 152],    
        [105, 153, 140],   
        [222, 215, 158],  
        [135, 113, 90]    
    ]
    return pattale


@DATASETS.register_module()
class FMBDataset(MMSegCustomDataset):
    """
    FMB Dataset for standard MMSegmentation.
    """
    
    CLASSES = (
        'background', 'Road', 'Sidewalk', 'Building', 'Lamp', 'Sign', 
        'Vegetation', 'Sky', 'Person', 'Car', 'Truck', 'Bus', 
        'Motorcycle', 'Bicycle', 'Pole'
    )

    PALETTE = get_class_colors()

    def __init__(self, **kwargs):
        super().__init__(
            img_suffix='.png',    
            seg_map_suffix='.png',  
            reduce_zero_label=False, 
            **kwargs)
        
    def results2img(self, results, imgfile_prefix, to_label_id, indices=None):
        if indices is None:
            indices = list(range(len(self)))

        mmcv.mkdir_or_exist(imgfile_prefix)
        result_files = []
        for result, idx in zip(results, indices):

            filename = self.img_infos[idx]['filename']
            basename = osp.splitext(osp.basename(filename))[0]

            png_filename = osp.join(imgfile_prefix, f'{basename}.png')
            
            result = result + 1

            output = Image.fromarray(result.astype(np.uint8))
            output.save(png_filename)
            result_files.append(png_filename)

        return result_files

    def format_results(self,
                       results,
                       imgfile_prefix,
                       to_label_id=True,
                       indices=None):
        if indices is None:
            indices = list(range(len(self)))

        assert isinstance(results, list), 'results must be a list.'
        assert isinstance(indices, list), 'indices must be a list.'

        result_files = self.results2img(results, imgfile_prefix, to_label_id,
                                        indices)
        return result_files



@DATASETS.register_module()
class FMBEnhanceDataset(EnhanceDataset):

    CLASSES = (
        'background', 'Road', 'Sidewalk', 'Building', 'Lamp', 'Sign', 
        'Vegetation', 'Sky', 'Person', 'Car', 'Truck', 'Bus', 
        'Motorcycle', 'Bicycle', 'Pole'
    )
    PALETTE = get_class_colors()
    def __init__(self, cfg, preprocess=None, stage="train", ignore_index=255, palette=None):
        super().__init__(
            data_root=cfg.datasets.root,
            height = cfg.datasets.image_height,
            width = cfg.datasets.image_width,
            path1=cfg.datasets.path1,
            path1_HQ=cfg.datasets.path1_HQ,
            path1_suffix=cfg.datasets.path1_suffix,
            path2=cfg.datasets.path2,
            path2_HQ=cfg.datasets.path2_HQ,
            path2_suffix=cfg.datasets.path2_suffix,
            label=cfg.datasets.label,
            label_suffix=cfg.datasets.label_suffix,
            stage=stage,
            split=cfg.datasets.split,
            ignore_index=ignore_index,
            preprocess=preprocess,
            classes=cfg.datasets.class_names,
            palette=palette
        )
        

    def evaluate(self, results, metric='mIoU', logger=None, **kwargs):
            if isinstance(metric, str):
                metric = [metric]
            allowed_metrics = ['mIoU']
            if not set(metric).issubset(set(allowed_metrics)):
                raise KeyError(f"metric {metric} type error. Correct:{allowed_metrics}")

            gt_seg_maps = []
            for img_info in self.img_infos:
                gt_path = img_info['label']
                gt_map = mmcv.imread(gt_path, flag='unchanged', backend='cv2')
                gt_seg_maps.append(gt_map)

           
            from mmseg.core.evaluation import eval_metrics
           
            ret_metrics = eval_metrics(
                results,
                gt_seg_maps,
                num_classes=len(self.CLASSES), 
                ignore_index=self.ignore_index,
                metrics=metric, 
                label_map=dict(),
                reduce_zero_label=False 
            )

            if 'IoU' in ret_metrics and 'mIoU' not in ret_metrics:
                ret_metrics['mIoU'] = np.nanmean(ret_metrics['IoU'])
            if 'Acc' in ret_metrics and 'mAcc' not in ret_metrics:
                ret_metrics['mAcc'] = np.nanmean(ret_metrics['Acc'])

            return ret_metrics