# 环境恢复说明

此目录保存上游提交、服务器环境版本及少量实际使用的补丁。任务代码保持历史实现；这是源码归档，完整的新机器安装尚未验证。

## 上游和补丁

| 目录 | 固定版本 | 补丁 |
|---|---|---|
| `ASPIRE/` | `fa00f0ef2bc1d91d594b9aa502c22133c9f538f7` | `ASPIRE.patch`：服务启动、产物记录、LIBERO 适配和 SAM3 点提示接口 |
| `LIBERO-Safety/` | `19ec8df23eedfbb9265bafd3e56495fcebfcfcd0` | `LIBERO-Safety.patch`：内置 robosuite 日志兼容 |
| `ASPIRE/third_party/robosuite/` | `a498b087d4bc5a3981e3d27030d09bc537a537f3` | `robosuite-aspire.patch`：日志兼容 |

ASPIRE 补丁只收录运行相关修改；服务器历史清理造成的文档、示例和 GIF 删除不属于补丁。

在本仓库根目录、对应目录尚不存在时，可以先恢复上游源码：

```bash
git clone https://github.com/NVlabs/ASPIRE.git ASPIRE
git -C ASPIRE checkout fa00f0ef2bc1d91d594b9aa502c22133c9f538f7
git -C ASPIRE submodule update --init --recursive
git -C ASPIRE/third_party/robosuite checkout a498b087d4bc5a3981e3d27030d09bc537a537f3
git -C ASPIRE apply ../environment/ASPIRE.patch
git -C ASPIRE/third_party/robosuite apply ../../../environment/robosuite-aspire.patch

git clone https://github.com/LIBERO-SAFETY/LIBERO-Safety.git LIBERO-Safety
git -C LIBERO-Safety checkout 19ec8df23eedfbb9265bafd3e56495fcebfcfcd0
git -C LIBERO-Safety apply ../environment/LIBERO-Safety.patch
cp environment/why-rtx4090.json ASPIRE/configs/profiles/why-rtx4090.json
```

随后按对应上游版本的安装说明配置 Python、CUDA 和服务环境，获取官方 assets／初始化状态，以及使用到的 SAM3、Contact-GraspNet 等权重。原环境中存在：

```text
ASPIRE/.venv-libero/
ASPIRE/.venv-sam3/
ASPIRE/.venv-graspnet/
ASPIRE/.venv-pyroki/
ASPIRE/.venv-curobo/
envs/libero-safety/
models/sam3/sam3.pt
```

原有 `runtime/libero-safety/setup_environment.py` 依赖 ASPIRE 仿真环境已经存在，并复用其依赖；同时包含 Debian 系库下载处理。它不是单独从空系统完成安装的入口。`deploy/` 保留 GPU 检查、服务检查与环境配置脚本，执行前核对路径。

原服务器通过 `tools/uv/uv` 和 `tools/python/cpython-3.11.18-linux-x86_64-gnu/bin/python3.11` 访问工具。`env.sh`、`configs/libero-safety/config.yaml` 及部分启动脚本含原始绝对路径。使用其他安装位置时需逐项调整。`why-rtx4090.json` 的 GPU 默认值也需按本机修改；支持 `--gpu`、`--sam-gpu` 的任务入口会使用传入编号。

## 已知恢复限制

- 微波炉 RSI41B 的阶段状态及记忆文件已删除；恢复入口前需要重新生成并验证检查点。
- 奶酪 L0 保留了初始化修复数据和 `series/RSI22_2/evaluation18/replay_runner.py` 入口。旧 `test_helpers.py` 单独作为入口仍引用历史 RSI20 位置；应通过保留的 RSI22.2 入口使用其中的辅助函数。
- 各轮策略源码未为此次上传改算法、改阈值或重跑测试。环境检查应与策略成绩分开记录。
- 安装后的模型、资产、虚拟环境和实验输出由 `.gitignore` 排除。
