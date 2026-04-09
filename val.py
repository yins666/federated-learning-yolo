# yolo_detector.py - 本地YOLOv8物体检测器
import cv2
from ultralytics import YOLO
import time
import os

def setup():
    """初始化，加载模型"""
    print("=" * 60)
    print("          YOLOv8 物体检测器")
    print("=" * 60)
    print("[1/3] 正在加载YOLOv8模型（首次需下载，请稍候）...")
    model = YOLO('./models/global/global_model_latest.pt')  # 自动下载轻量版模型
    print("✅ 模型加载成功！可识别80种常见物体。")
    print("[2/3] 准备完成。")
    return model

def detect_image(model, image_path):
    """模式1：检测图片文件"""
    print(f"\n📷 正在检测图片: {os.path.basename(image_path)}")
    if not os.path.exists(image_path):
        print("❌ 文件不存在，请检查路径。")
        return
    
    # 执行检测
    results = model.predict(source=image_path, conf=0.1, save=True)
    
    # 显示并打印结果
    for result in results:
        # 显示带框的图片
        im_array = result.plot()  # 绘制了检测框的图片数组
        cv2.imshow("检测结果", im_array)
        print("✅ 检测完成！窗口中显示带框结果。")
        print("   按任意键关闭窗口。")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # 打印检测到的物体统计
        if len(result.boxes) > 0:
            print("\n📊 检测到的物体:")
            names = model.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = names[cls_id]
                print(f"   - {name} (置信度: {conf:.1%})")
        else:
            print("⚠️  未检测到任何物体。")

    print(f"\n💾 结果图片已自动保存至: runs/detect/predict/")
def detect_camera(model):
    """模式2：实时摄像头检测（已优化显示时长）"""
    print("\n🎥 进入实时摄像头检测模式")
    print("-" * 40)
    print("操作说明:")
    print("  1. 将物体对准摄像头。")
    print("  2. 检测结果会实时显示在画面左上角。")
    print("  3. 按 'S' 键保存当前截图。")
    print("  4. 按 'Q' 键或ESC键退出程序。")
    print("-" * 40)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 无法打开摄像头。请检查是否被其他程序占用。")
        return

    print("✅ 摄像头已开启。开始检测...")

    # 控制检测频率和结果显示时长的变量
    detection_interval = 5    # 每5帧进行一次AI识别
    result_hold_frames = 10    # 识别结果在屏幕上持续显示的帧数
    
    frame_count = 0
    last_detection_results = []  # 保存上一次的检测结果
    hold_counter = 0              # 结果显示倒计时
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        display_frame = frame.copy()  # 用于显示的帧副本
        
        # 每隔一定帧数进行一次YOLO检测
        if frame_count % detection_interval == 0:
            # 使用YOLO检测当前帧
            results = model.predict(source=frame, conf=0.1, verbose=False)
            if results and len(results[0].boxes) > 0:
                last_detection_results = results[0]
                hold_counter = result_hold_frames  # 重置结果显示计数器
            else:
                last_detection_results = []
            frame_count = 0  # 防止frame_count过大
        
        frame_count += 1
        
        # 如果还有“显示时长”，就绘制上一次的检测结果
        if hold_counter > 0 and last_detection_results:
            # 直接使用YOLO内置的绘图功能，绘制到display_frame上
            annotated_frame = last_detection_results.plot()
            # 我们将annotated_frame上的标注区域，覆盖到display_frame上
            # 这是一个简化的融合，确保结果显示稳定
            display_frame = annotated_frame
            hold_counter -= 1
        
        # 显示提示文字
        cv2.putText(display_frame, f"Hold Frames: {hold_counter}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 显示画面
        cv2.imshow("YOLO实时检测 (按Q退出，按S保存)", display_frame)
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # 'q' 或 ESC 退出
            break
        elif key == ord("s"):  # 's' 保存截图
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"result/detection_{timestamp}.jpg"
            # 保存当前带结果的显示帧
            cv2.imwrite(filename, display_frame)
            print(f"✅ 截图已保存为: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("摄像头检测模式结束。")
def main():
    """主菜单"""
    model = setup()
    
    while True:
        print("\n" + "=" * 60)
        print("请选择检测模式:")
        print("  1. 检测图片文件")
        print("  2. 开启实时摄像头检测")
        print("  3. 退出程序")
        print("=" * 60)

        choice = input("请输入选项 (1/2/3): ").strip()

        if choice == '1':
            img_path = input("请输入图片的完整路径（可直接拖拽图片到此）: ").strip('\"')
            detect_image(model, img_path)
        elif choice == '2':
            detect_camera(model)
        elif choice == '3':
            print("感谢使用，再见！")
            break
        else:
            print("❌ 无效输入，请重新选择。")

if __name__ == "__main__":
    main()