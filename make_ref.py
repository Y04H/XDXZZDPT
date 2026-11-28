# -*- coding: utf-8 -*-
"""
抓取"本局完成图"当参考图。
用法：
    python make_ref.py
流程：程序会等你按回车 → 这时点开游戏里的【完整图预览】按钮 → 按回车，
      自动截图、裁掉木框、存成 ref.png。
"""
import sys
import cv2
import auto_puzzle as ap


def main():
    print("=" * 46)
    print(" 1. 在手机上点开游戏里的『完整图预览』（就是那张完整画）")
    print(" 2. 画面停在完整图上时，回到这个窗口按回车")
    print("=" * 46)
    input("按回车开始截图…")

    img = ap.screencap()
    if img is None:
        sys.exit("[!] 截图失败，先把 .\\adb.exe devices 确认能列出设备")

    box = ap.find_wood_frame(img)
    if box:
        x, y, w, h = ap.inset(box)
        art = img[y:y + h, x:x + w]
        print(f"[*] 检测到木框 {box}，已裁出画面 {art.shape[1]}x{art.shape[0]}")
    else:
        art = img
        print("[!] 没检测到木框，直接整张保存（可能含背景，匹配会受影响）")

    cv2.imwrite("ref.png", art)
    print("[√] 已保存 ref.png")


if __name__ == "__main__":
    main()