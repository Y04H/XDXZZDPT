# -*- coding: utf-8 -*-
"""
校准：框出【棋盘面板】和【托盘条】，打印出要填进 auto_puzzle.py 的两个矩形。
用法：
    python calibrate.py              # 用 adb 实时截一张
    python calibrate.py 截图.png     # 用已有图片
操作：鼠标拖一个框松手 = 记一个区域。先框棋盘（木框外沿），再框【底部托盘搜索带】：把整排碎片都框进去，
      上下各多留约半个碎片的余量（新版检测会在带内自动找碎片，不需要框得很紧）。
      按 s 打印结果，按 r 重选，按 q 退出。
"""
import sys
import cv2
import auto_puzzle as ap


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    img = cv2.imread(path) if path else ap.screencap()
    if img is None:
        sys.exit("拿不到图：检查 adb 是否可用，或传一张图片路径")
    H, W = img.shape[:2]
    rects, stage, drag = {}, 0, [None, None]
    base = img.copy()

    def draw():
        v = base.copy()
        names = {0: "panel", 1: "tray"}
        for k, (p1, p2) in rects.items():
            cv2.rectangle(v, p1, p2, (0, 255, 0), 3)
            cv2.putText(v, names.get(k, k), p1, cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)
        if drag[0]:
            cv2.rectangle(v, drag[0], drag[1], (0, 0, 255), 2)
        return v

    def on_mouse(ev, x, y, flags, param):
        nonlocal drag, stage
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag = [(x, y), (x, y)]
        elif ev == cv2.EVENT_MOUSEMOVE and drag[0]:
            drag[1] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            p1, p2 = drag[0], (x, y)
            if p1 and abs(p1[0] - p2[0]) > 20 and abs(p1[1] - p2[1]) > 20:
                if stage == 0:
                    rects[0] = (p1, p2); stage = 1
                    print("[棋盘] 已记，接着框【底部托盘条】")
                elif stage == 1:
                    rects[1] = (p1, p2); stage = 2
                    print("[托盘搜索带] 已记，按 s 打印结果")
            drag = [None, None]

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        cv2.imshow("calibrate", draw())
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            rects.clear(); stage = 0
        if k == ord("s") and 0 in rects and 1 in rects:
            def to_norm(p1, p2):
                x0, y0 = p1; x1, y1 = p2
                return [round(min(x0, x1) / W, 4), round(min(y0, y1) / H, 4),
                        round(abs(x1 - x0) / W, 4), round(abs(y1 - y0) / H, 4)]
            print("\n===== 复制到 auto_puzzle.py =====")
            print(f"PANEL_RECT = {to_norm(*rects[0])}")
            print(f"TRAY_RECT  = {to_norm(*rects[1])}")
            print("================================")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()