# CUDA_VISIBLE_DEVICES=0 conda run -n g2a python /home/liusy/toybox/gsa_visual.py \
#     --img /home/liusy/toybox/42446540_201470.345.png \
#     --dino-config /data16t/liusy/miniconda3/envs/g2a/lib/python3.10/site-packages/groundingdino/config/GroundingDINO_SwinT_OGC.py \
#     --dino-weights /data16t/liusy/checkpoints/Grounded-SAM/groundingdino_swint_ogc.pth \
#     --sam-weights /data16t/liusy/checkpoints/Grounded-SAM/sam_vit_h_4b8939.pth \
#     --text-prompts \
#         "television displaying fire . remote control" \
#         "wooden tv stand . yellow flower" \
#         "dining table . dining chair" \
#         "white refrigerator . kitchen area" \
#         "electronics . furniture . plant" \
#         "objects on the tv stand" \
#     --box-threshold 0.25 \
#     --text-threshold 0.2 \
#     --device cuda:0 \
#     --output-dir ./visualization_results/003

#效果较好的室外提示词
#  default=["walls . furniture . fixtures", 
#                                 "indoor scene . objects", 
#                                 "structures . objects . landmarks",
#                                 "architectural features . structural elements"],
import cv2
import numpy as np
import torch
import os
import argparse
from pathlib import Path


def get_device(device_str=None):
    """获取有效的设备字符串"""
    if device_str and device_str.strip():
        if device_str.startswith('cuda:'):
            # 检查指定的GPU是否可用
            gpu_id = int(device_str.split(':')[1])
            if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
                # 显式设置CUDA设备
                torch.cuda.set_device(gpu_id)
                return device_str
            else:
                print(f"警告: 指定的GPU {gpu_id} 不可用，将使用默认GPU")
        return device_str
    return "cuda:5" if torch.cuda.is_available() else "cpu"

def load_groundingdino_model(config_path, checkpoint_path):
    """加载Grounding-DINO模型"""
    from groundingdino.util.inference import load_model
    return load_model(config_path, checkpoint_path)

def load_sam_model(sam_checkpoint, device=None):
    """加载SAM分割模型"""
    from segment_anything import sam_model_registry, SamPredictor
    # 确保device不为空
    if device is None or device == "":
        device = "cuda:5" if torch.cuda.is_available() else "cpu"
    
    # 获取GPU ID
    if device.startswith('cuda:'):
        gpu_id = int(device.split(':')[1])
        torch.cuda.set_device(gpu_id)
    
    sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
    sam.to(device=device)
    return SamPredictor(sam)

def visualize_bounding_boxes(image, boxes, phrases, scores):
    """可视化Grounding-DINO生成的边界框"""
    result_image = image.copy()
    
    # 为每个边界框和标签绘制矩形和文本
    for i, (box, phrase, score) in enumerate(zip(boxes, phrases, scores)):
        x0, y0, x1, y1 = box.astype(int)
        
        # 绘制边界框
        color = (0, 255, 0)  # 绿色
        thickness = 2
        cv2.rectangle(result_image, (x0, y0), (x1, y1), color, thickness)
        
        # 准备标签文本
        label = f"{phrase}: {score:.2f}"
        
        # 计算文本大小
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        text_thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        
        # 绘制文本背景
        cv2.rectangle(result_image, (x0, y0 - text_height - 10), 
                     (x0 + text_width, y0), color, -1)
        
        # 绘制文本
        cv2.putText(result_image, label, (x0, y0 - 5), 
                   font, font_scale, (255, 255, 255), text_thickness)
    
    return result_image

def visualize_sam_masks(image, masks, boxes, phrases, scores):
    """可视化SAM生成的掩码"""
    result_image = image.copy()
    
    # 创建颜色映射
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色  
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (255, 0, 255),  # 洋红
        (0, 255, 255),  # 青色
        (128, 0, 128),  # 紫色
        (255, 165, 0),  # 橙色
    ]
    
    # 为每个掩码应用不同颜色
    for i, (mask, box, phrase, score) in enumerate(zip(masks, boxes, phrases, scores)):
        color = colors[i % len(colors)]
        
        # 创建彩色掩码
        colored_mask = np.zeros_like(result_image)
        colored_mask[mask] = color
        
        # 将掩码叠加到结果图像上
        alpha = 0.5
        result_image = cv2.addWeighted(result_image, 1, colored_mask, alpha, 0)
        
        # 绘制边界框
        x0, y0, x1, y1 = box.astype(int)
        cv2.rectangle(result_image, (x0, y0), (x1, y1), color, 2)
        
        # 添加标签
        label = f"{phrase}: {score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        text_thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        
        # 绘制文本背景
        cv2.rectangle(result_image, (x0, y0 - text_height - 10), 
                     (x0 + text_width, y0), color, -1)
        
        # 绘制文本
        cv2.putText(result_image, label, (x0, y0 - 5), 
                   font, font_scale, (255, 255, 255), text_thickness)
    
    return result_image

def get_semantic_detection_and_segmentation(img_path, text_prompt, grounding_dino_model, sam_predictor, 
                                          box_threshold=0.25, text_threshold=0.2):
    """获取指定文本提示对应的检测框和分割掩码"""
    from groundingdino.util.inference import load_image, predict
    
    # 使用Grounding-DINO检测边界框
    image_source, image = load_image(img_path)
    boxes, logits, phrases = predict(
        model=grounding_dino_model,
        image=image,
        caption=text_prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold
    )
    
    # 图像尺寸转换
    H, W, _ = image_source.shape
    boxes_pixel = boxes * torch.Tensor([W, H, W, H])
    boxes_pixel = boxes_pixel.cpu().numpy().astype(np.int32)
    
    # 计算置信度分数
    scores = logits.cpu().numpy()
    
    # 使用SAM生成掩码
    sam_predictor.set_image(image_source)
    masks = []
    
    for box in boxes_pixel:
        x0, y0, x1, y1 = box
        sam_box = np.array([[x0, y0, x1, y1]])
        sam_masks, _, _ = sam_predictor.predict(
            box=sam_box[0],
            multimask_output=False
        )
        masks.append(sam_masks[0])
    
    return image_source, boxes_pixel, masks, phrases, scores

def single_image_semantic_visualization(img_path, output_dir, dino_config, dino_weights, sam_weights, 
                                      text_prompts, device=None, box_threshold=0.25, text_threshold=0.2):
    """对单张图像进行语义检测和分割可视化"""
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 检查图像是否存在
    if not os.path.exists(img_path):
        raise ValueError(f"图像文件不存在: {img_path}")
    
    # 确保device不为空
    if device is None or device == "":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载模型
    print("加载Grounding-DINO和SAM模型...")
    grounding_dino_model = load_groundingdino_model(dino_config, dino_weights)
    sam_predictor = load_sam_model(sam_weights, device)
    
    # 获取图像文件名（不含扩展名）
    img_name = Path(img_path).stem
    
    # 处理每个文本提示
    for i, prompt in enumerate(text_prompts):
        print(f"\n处理文本提示 {i+1}/{len(text_prompts)}: '{prompt}'")
        
        try:
            # 获取检测和分割结果
            image, boxes, masks, phrases, scores = get_semantic_detection_and_segmentation(
                img_path, prompt, grounding_dino_model, sam_predictor, box_threshold, text_threshold
            )
            
            print(f"检测到 {len(boxes)} 个对象: {phrases}")
            
            if len(boxes) > 0:
                # 生成Grounding-DINO边界框可视化
                bbox_result = visualize_bounding_boxes(image, boxes, phrases, scores)
                bbox_filename = f"{img_name}_prompt{i+1}_bboxes.png"
                bbox_path = output_dir / bbox_filename
                cv2.imwrite(str(bbox_path), bbox_result)
                print(f"边界框可视化已保存: {bbox_path}")
                
                # 生成SAM掩码可视化
                mask_result = visualize_sam_masks(image, masks, boxes, phrases, scores)
                mask_filename = f"{img_name}_prompt{i+1}_masks.png"
                mask_path = output_dir / mask_filename
                cv2.imwrite(str(mask_path), mask_result)
                print(f"掩码可视化已保存: {mask_path}")
                
                # 计算掩码覆盖率
                total_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)
                for mask in masks:
                    total_mask = total_mask | mask
                coverage = np.sum(total_mask) / (image.shape[0] * image.shape[1]) * 100
                print(f"总掩码覆盖率: {coverage:.2f}%")
                
            else:
                print("未检测到任何对象")
                
        except Exception as e:
            print(f"处理提示 '{prompt}' 时出错: {e}")
            continue
    
    # 保存原始图像副本用于对比
    original_path = output_dir / f"{img_name}_original.png"
    original_image = cv2.imread(img_path)
    cv2.imwrite(str(original_path), original_image)
    print(f"\n原始图像已保存: {original_path}")
    
    # 生成处理报告
    report_path = output_dir / f"{img_name}_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("单图像语义检测和分割报告\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"输入图像: {img_path}\n")
        f.write(f"输出目录: {output_dir}\n")
        f.write(f"使用设备: {device}\n")
        f.write(f"边界框阈值: {box_threshold}\n")
        f.write(f"文本阈值: {text_threshold}\n\n")
        f.write("文本提示:\n")
        for i, prompt in enumerate(text_prompts, 1):
            f.write(f"{i}. {prompt}\n")
        f.write(f"\n处理完成时间: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}\n")
    
    print(f"\n处理报告已保存: {report_path}")
    print("\n处理完成！所有结果已保存到输出目录。")

def main():
    parser = argparse.ArgumentParser(description="单图像语义检测和分割可视化工具")
    
    # 图像路径参数
    parser.add_argument("--img", type=str, required=True,
                        help="输入图像的路径")
    
    # 模型路径参数
    parser.add_argument("--dino-config", type=str, 
                        help="Grounding-DINO配置文件的路径")
    parser.add_argument("--dino-weights", type=str, 
                        help="Grounding-DINO模型权重的路径")
    parser.add_argument("--sam-weights", type=str, 
                        help="SAM模型权重的路径")
    
    # 文本提示参数
    parser.add_argument("--text-prompts", type=str, nargs='+', 
                        default=["walls . furniture . fixtures", 
                                "indoor scene . objects", 
                                "structures . objects . landmarks",
                                "architectural features . structural elements"],
                        help="用于检测的文本提示列表")
    
    # 阈值参数
    parser.add_argument("--box-threshold", type=float, default=0.25,
                        help="Grounding-DINO边界框置信度阈值")
    parser.add_argument("--text-threshold", type=float, default=0.2,
                        help="Grounding-DINO文本匹配阈值")
    
    # 设备参数
    parser.add_argument("--device", type=str, default="cuda:5", 
                        help="运行模型的设备，例如：'cuda:5' 或 'cpu'。")
    
    # 输出路径参数
    parser.add_argument("--output-dir", type=str, default="visualization_results",
                        help="结果保存的目录路径")
    
    args = parser.parse_args()
    
    # 设置默认模型路径（如果未指定）
    if args.dino_config is None or args.dino_weights is None or args.sam_weights is None:
        print("请指定模型路径参数，或修改代码中的默认路径")
        print("需要的参数:")
        print("  --dino-config: Grounding-DINO配置文件路径")
        print("  --dino-weights: Grounding-DINO模型权重路径") 
        print("  --sam-weights: SAM模型权重路径")
        return
    
    # 确保device参数不为空
    if args.device == "":
        args.device = "cuda:5" if torch.cuda.is_available() else "cpu"
    
    # 显式设置CUDA设备
    if args.device.startswith('cuda:'):
        gpu_id = int(args.device.split(':')[1])
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)
            # 清空GPU缓存
            torch.cuda.empty_cache()
            print(f"\nGPU信息:")
            print(f"可用GPU数量: {torch.cuda.device_count()}")
            print(f"当前使用GPU: {args.device}")
            print(f"当前CUDA设备: {torch.cuda.current_device()}")
            print(f"GPU名称: {torch.cuda.get_device_name(torch.cuda.current_device())}")
            print(f"GPU总内存: {torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024 / 1024:.2f} MB")
            print(f"GPU可用内存: {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MB 已分配")
            print(f"GPU可用内存: {torch.cuda.memory_reserved() / 1024 / 1024:.2f} MB 已保留")

    # 运行单图像语义可视化
    try:
        single_image_semantic_visualization(
            args.img, args.output_dir,
            args.dino_config, args.dino_weights, args.sam_weights,
            args.text_prompts, args.device, 
            args.box_threshold, args.text_threshold
        )
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()