# 浦江话采集标注台

浏览器连麦克风，边录边标，数据直接写入项目的 `data/raw/` 与 `data/manifests/labels.csv`。

参考了 [AudioCrowd](https://github.com/thiswillbeyourgithub/AudioCrowd)（麦克风采集 + 自动入库）和 [SpeechCollector](https://github.com/neuralwork/speech-collector)（说话人任务流）的思路，做成更轻量的本地单机版（无需 Postgres / Gradio）。

## 启动

在项目根目录：

```bash
bash annotator/start.sh
```

浏览器打开：http://127.0.0.1:7860

### 在 GPU 服务器上跑、本机用麦克风

麦克风必须在**你面前的电脑**上授权。推荐本机启动；若坚持服务器部署：

```bash
# 服务器
HOST=0.0.0.0 PORT=7860 bash annotator/start.sh

# 本机（WSL/笔记本）做端口转发后访问
ssh -L 7860:127.0.0.1:7860 catcatyu@192.168.1.10
```

> 注意：通过 `http://192.168.1.10:7860` 直连时，部分浏览器在非 localhost / 非 HTTPS 下会禁止麦克风。优先用 `127.0.0.1` + SSH 转发。

## 两种模式

| 模式 | 怎么用 | 标签从哪来 |
|------|--------|------------|
| **朗读** | 用浦江话读屏幕上的普通话句子 | 提示句本身 |
| **自由说** | 自由说一段，再填普通话意思 | 你手写的转写 |

## 产出文件

- `data/raw/S001/*.wav`（及原始 webm）
- `data/wav/S001/*.wav`（16 kHz mono）
- `data/manifests/labels.csv`

标完一批后告诉我，我可以转成 `train/valid/test.jsonl` 并开训。

## 改提示句

编辑 `annotator/prompts/default.txt`，一行一句，`#` 开头为注释。
