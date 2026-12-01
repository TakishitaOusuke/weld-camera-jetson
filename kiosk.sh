#!/bin/bash
# 溶接欠陥検出デバイス: 起動後にUIを全画面(キオスク)で開く
# ~/.config/autostart/weld-kiosk.desktop から呼ばれる
export DISPLAY=:0

# パネル (Waveshare 5inch HDMI LCD (H), DP->HDMI変換経由) は Jetson 側で
# DFP-1 として認識される。/etc/X11/xorg.conf で実EDID (/etc/X11/weld-edid.bin)
# を CustomEDID として固定済み。セッション側が別モードを掴むことがあるので、
# ここで明示的に 800x480 へ切り替える (ブラウザ起動前にやること)
xrandr --output DP-1 --mode 800x480 2>/dev/null
xrandr --fb 800x480 2>/dev/null
# 画面消灯・DPMS を無効化 (ロックは gsettings 側でも無効化済み)
xset s off -dpms 2>/dev/null
xset s noblank 2>/dev/null

# デバイスサーバー (systemd: weld-device) が応答するまで待つ
for i in $(seq 1 60); do
  if curl -s -o /dev/null --max-time 2 http://localhost:8080/api/status; then
    break
  fi
  sleep 2
done

# ブラウザは Firefox (公式 aarch64 tarball, ~/firefox)。snap版 Chromium は
# Jetson (L4T) の snap-confine 制約で起動できないため使わない。
exec "$HOME/firefox/firefox" --kiosk --profile "$HOME/weld/ffprofile" \
  http://localhost:8080/
