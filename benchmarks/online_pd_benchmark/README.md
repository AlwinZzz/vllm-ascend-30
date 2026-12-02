# Online PD 冒烟脚本

本目录与 `offline_pd_benchmark`（单侧离线基准）对应，用于在 291 的共享 qrun 环境中验证 Kimi K3 的 P/D 分离在线 serving：启动 P、D 两个服务和代理，发送请求，并检查本地与 Store 外部前缀复用。模型相关的启动器放在 `kimi_k3/`，后续支持 Kimi K3.1 时，新增同级的 `kimi_k3_1` 目录即可，公共流程不需要复制。

## 目录结构

```text
online_pd_benchmark/
├── common_env.sh              # 公共 CANN、HCCL、Mooncake 环境变量
├── pd_smoke.sh                # 公共 qrun 入口，按 MODEL_FAMILY 选择模型目录
├── send_request.sh            # 公共请求、warm 命中和 reset 流程
├── start_proxy.sh             # 公共 P/D 代理
└── kimi_k3/
    ├── start_prefill.sh / start_decode.sh                # Direct 模式
    └── start_prefill_store.sh / start_decode_store.sh    # Store 模式
```

默认拓扑：Direct 为 P TP4、D TP4/DCP4；Store 为 P TP4/DCP2、D TP4/DCP4，C8 原生页为 1664。本脚本作为团队公共基线入口，所有关键运行参数（`MAXLEN`、`KVMEM_BYTES`、`P_MAXBATCH`/`D_MAXBATCH`、`MAX_NUM_SEQS`、`P_DCP`/`DCP`、`STORE_SEGMENT_SIZE`、`PD_STORE_SALT` 等）均支持按各自测试侧重点通过命令行或 `PD_ENV_FILE` 覆盖。

## 291 运行前提

- checkout 和输出目录在容器内必须挂载到相同的绝对路径。
- 使用工作区账号自有的容器，镜像基于 `vllm-k3:v1`。模型目录需可读，缓存目录需可写；设置 `XDG_CACHE_HOME` 时保留调用方 HOME 并指向用户级可写缓存。
- 站点环境文件负责导出 vLLM、Ascend 扩展、DSpark DSL 和自定义算子搜索路径。
- `MODEL_PATH`、`DRAFT_MODEL_PATH` 在命令行显式传入。291 上的 H48 权重为 `/home/models/Kimi-K3-C8-112E-H48`，draft 权重为 `/home/models/Kimi-K3-DSpark-Block5-H48`。
- 优先级：命令行显式参数 > `PD_ENV_FILE` > 启动器默认值。
- DCP2/DCP4 和 P 侧 Store 组合依赖 vllm-ascend 的 C8 Mooncake Store 支持（`mooncake-1128` 分支，`SUPPORTED_C8_DCP_SIZES` 含 2/4）。`releases/v0.30.0` 当前的 C8 校验只接受 DCP 1/8，且 KV producer 要求 DCP1，需等该分支合入后再跑。

## Direct 模式

```bash
export PD_CONTAINER=your_container_name
export PD_ENV_FILE=/path/in/container/to/env.sh
export MODEL_PATH=/home/models/Kimi-K3-C8-112E-H48
export DRAFT_MODEL_PATH=/home/models/Kimi-K3-DSpark-Block5-H48
qrun-next run --num-cards 8 --timeout 1800 --name kimi-k3-pd-direct -- \
    env PD_CONTAINER="$PD_CONTAINER" PD_ENV_FILE="$PD_ENV_FILE" \
    MODEL_PATH="$MODEL_PATH" DRAFT_MODEL_PATH="$DRAFT_MODEL_PATH" \
    "$PWD/pd_smoke.sh"
```

Direct 使用 P TP4、D TP4/DCP4、长度 8192、token batch 512，每个服务 4 条序列。默认请求 512 token。

## Store 模式

```bash
qrun-next run --num-cards 8 --timeout 1800 --name kimi-k3-pd-store -- \
    env PD_CONTAINER="$PD_CONTAINER" PD_ENV_FILE="$PD_ENV_FILE" \
    MODEL_PATH="$MODEL_PATH" DRAFT_MODEL_PATH="$DRAFT_MODEL_PATH" \
    "$PWD/pd_smoke.sh" --store
```

Store 默认对齐 291 H48 低时延实测配置：P TP4/DCP2（`HCCL_BUFFSIZE=200`、固定 KV `8 GiB` 即 `KVMEM_BYTES=8589934592`、token batch `13312`），D TP4/DCP4（`HCCL_BUFFSIZE=800`、`D_UTIL=0.90`、token batch `16384`、开启 prefix caching）；两端默认上下文上限 `MAXLEN=820256`、`max-num-seqs=16`。3 个投机 token 下，D 侧图捕获尺寸 `[32, 64]` 对应 8 和 16 条完整验证序列，更小的 batch 会被填充。

P 侧使用 `MultiConnector` 组合 `MooncakeConnectorV2` 和 `AscendStoreConnector`，D 侧直接拉取 KV。P 侧每个 rank 默认注册 `70 GiB` DRAM segment，保留 SSD offload（`24 GiB` / LRU），默认 salt 为 `k3-c8-h48-112e-tp4-pdcp2-ddcp4-v1`，加载失败按失败处理。

### 常见验证模式与按需调参

- **默认 Store 冒烟（65,536 token × 5）**：清 P 本地 prefix cache 并校验两次 warm 请求的外部命中计数增长。
- **128K 输入 / 1024 输出单请求验证**：显式传 `PD_TEST_CASE=128k_1k`，断言返回 `(131072, 1024)`：

  ```bash
  qrun-next run --num-cards 8 --timeout 1800 --name kimi-k3-pd-128k-1k -- \
      env PD_CONTAINER="$PD_CONTAINER" PD_ENV_FILE="$PD_ENV_FILE" \
      MODEL_PATH="$MODEL_PATH" DRAFT_MODEL_PATH="$DRAFT_MODEL_PATH" \
      PD_TEST_CASE=128k_1k "$PWD/pd_smoke.sh" --store
  ```

- **拉长到 1M 上下文**：同步放开上下文上限、P 侧 KV 显存配额及 qrun 超时：

  ```bash
  MAXLEN=1048576 KVMEM_BYTES=10737418240 STORE_REQUEST_TOKENS=1048544
  ```

- **按测试侧重点调整参数**（通过 qrun 的 `env` 或 `PD_ENV_FILE` 覆盖）：
  - Batch 与并发：`P_MAXBATCH` / `D_MAXBATCH`（或统一 `MAXBATCH`）、`P_MAX_NUM_SEQS` / `D_MAX_NUM_SEQS`（或 `MAX_NUM_SEQS`）、`P_UTIL` / `D_UTIL`（或 `UTIL`；注意 P 侧显式配置 `KVMEM_BYTES` 时以 `KVMEM_BYTES` 为准）。
  - 拓扑与缓存：`P_DCP`、`DCP`、`BLOCK`、`INTERLEAVE`、`STORE_SEGMENT_SIZE`、`PD_STORE_SALT`。
  - 挂载外部压测客户端（如 AIPerf）：将 `PD_CLIENT_SCRIPT` 指向保活脚本，并显式设置 `PD_PROXY_HOST=0.0.0.0`。

## 模型目录与后续 K3.1

`pd_smoke.sh` 默认使用 `${MODEL_FAMILY:-kimi_k3}/` 下的四个启动器。新增 K3.1 时，在本目录下创建 `kimi_k3_1`，放入同名的四个 `start_*.sh`，然后通过：

```bash
MODEL_FAMILY=kimi_k3_1
```

选择新模型，并传入对应的 `MODEL_PATH`、`DRAFT_MODEL_PATH`。公共的 `common_env.sh`、`pd_smoke.sh`、`send_request.sh`、`start_proxy.sh` 不需要复制。

更换 checkpoint 时，同步核对启动器默认值或 `PD_ENV_FILE` 中的 `KVMEM_BYTES`、`MAXLEN` 和 `PD_STORE_SALT`。

## 日志与排障

launcher 在 Docker 启动前打印绝对运行目录和日志路径：

```text
outputs/online_pd_benchmark/<时间戳>/
outputs/online_pd_benchmark_store/<时间戳>/
```

查看：

```bash
cd "$RUN_DIR"
tail -F runner.log prefill/prefill.log decode/decode.log proxy/proxy.log request/client.log
ls request/
```

qrun 后台任务使用：

```bash
qrun-next logs <job-id>
```

- 源码记录：`runtime/source.sha`、`runtime/import.log`。
- 端口：代理 7180、P 7100、D 7101。P/D 服务只监听 loopback，仅在需要时对外暴露代理。
- 权重目录缺少兼容 tokenizer 时设置 `TOKENIZER_PATH`。
- 覆盖默认路由网卡：设置 `NIC_NAME`。
- 覆盖 CANN 环境：设置 `CANN_ENV`；`PD_ENV_FILE` 在 CANN 初始化之后执行。
- 当前运行时上限可用 `qrun-next devices` 查看。
- warm 请求会重置 P 本地 prefix cache，并检查 P 侧外部命中计数是否增加。
- SSD eviction 需要足够多的不同数据跨过配置的高水位。
- 可选参数通过 qrun 的 `env` 命令显式传入。

## 当前验证边界

当前脚本覆盖 C8 P/D 分离式 prefill、P 侧 Store 外部前缀复用和 warm 命中。以下内容需要单独验收：

- SSD-only 回读和逐字节一致性；
- 完整模型 C8 与 BF16/C16 的精度对照；
- 长历史、并发和正式性能基准。

退出阶段的 native allocator 日志不属于请求成功判据。
