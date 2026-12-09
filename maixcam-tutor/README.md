# maixcam-tutor

MaixCAM Pro 动手导师。学生自己完成刷机、MaixVision、`camera.Camera(320, 224)`、GC4653 棋盘格标定、四角点标注和 `solvePnP`。导师只讲解下一步。

## 本地试

在本目录运行：

```bash
npx --yes "@grok/agent-sdk@0.7.8" dev
```

浏览器打开 `http://127.0.0.1:3000/playground`。

第一句可以发：`我是新手，从第一课开始。`

GitHub：在 `ltien7268fm-cpu/maixcam-yolo-and-pnp` 新开一个 issue，或在评论里写 `@maixcam-tutor`。部署并接上 Cursor 的 GitHub 连接之后才会唤醒。

## 检查

```bash
npx --yes "@grok/agent-sdk@0.7.8" validate --dir .
npx tsc --noEmit -p .
```
