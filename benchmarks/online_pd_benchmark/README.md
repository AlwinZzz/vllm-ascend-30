# Online PD 冒烟与基线启动脚本

本目录与 `offline_pd_benchmark`（单侧离线基准）对应，用于在 291 的共享 qrun 环境中验证 Kimi K3 的 P/D 分离在线 serving：启动 P、D 两个服务和代理，发送请求，并检查本地与 Store 外部前缀复用。模型启动器放在 `kimi_k3/`，后续支持 Kimi K3.1 时只需新增同级的 `kimi_k3_1/`（含 `start_prefill.sh` 和 `start_decode.sh`），公共流程无需复制。

## 目录结构

```text
online_pd_benchmark/
├── common_env.sh              # 公共 CANN、HCCL、Mooncake 环境变量与 RPC 目录
├── pd_smoke.sh                # 公共 qrun 入口，按 MODEL_FAMILY 选择模型目录
├── send_request.sh            # 公共请求、warm 命中、128k_1k 和 reset 流程
├── start_proxy.sh             # 公共 P/D 代理
└── kimi_k3/
    ├── start_prefill.sh       # P 侧启动器（通过 PD_MODE=direct|store 切换）
    └── start_decode.sh        # D 侧启动器（通过 PD_MODE=direct|store 切换）
```

## 291 运行前提

- checkout 和输出目录在容器内必须挂载到相同的绝对路径。
- 使用账号自有的 `vllm-k3:v1` 容器；模型目录需可读，缓存目录需可写（设置 `XDG_CACHE_HOME` 时保留调用方 HOME 并指向可写缓存）。
- `PD_ENV_FILE` 负责导出站点依赖路径（vLLM、Ascend 扩展、DSpark DSL 和自定义算子）。
- `MODEL_PATH`、`DRAFT_MODEL_PATH` 在命令行显式传入。291 上的 H48 权重路径为 `/home/models/Kimi-K3-C8-112E-H48`，draft 权重为 `/home/models/Kimi-K3-DSpark-Block5-H48`。
- 配置优先级：**命令行显式参数 > `PD_ENV_FILE` > 启动器默认值**。`pd_smoke.sh` 自动透传基础参数及 `PD_*` / `P_*` / `D_*` / `STORE_*` / `DIRECT_*` / `VLLM_ASCEND_*` 前缀环境变量。

## Direct 模式（轻量功能冒烟）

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

Direct 在 Store 同套引擎开关（C8 PA_NZ、`enable_mega_kda_replayssm`、`enable_fused_mc2=2`、`enable_flashcomm1`、`enable_npugraph_ex`）的基础上去掉 Mooncake Store，并采用轻量冒烟默认规格：P TP4/DCP1（`max-num-seqs=4`）、D TP4/DCP4（`max-num-seqs=8`、图捕获 `[32]` 以匹配 MegaKDA 优化路径）、`MAXLEN=8192`、token batch `512`，默认发送 512 token 请求。

## Store 模式（291 H48 低时延基线）

```bash
qrun-next run --num-cards 8 --timeout 1800 --name kimi-k3-pd-store -- \
    env PD_CONTAINER="$PD_CONTAINER" PD_ENV_FILE="$PD_ENV_FILE" \
    MODEL_PATH="$MODEL_PATH" DRAFT_MODEL_PATH="$DRAFT_MODEL_PATH" \
    "$PWD/pd_smoke.sh" --store
```

Store 默认对齐 291 H48 实测配置：
- **P 侧**：TP4/DCP2、`P_HCCL_BUFFSIZE=200`、固定 KV `8 GiB`（`KVMEM_BYTES=8589934592`，同时保留 `P_UTIL=0.94`）、`P_MAXBATCH=13312`、`P_MAX_NUM_SEQS=16`，`MultiConnector` 组合 `MooncakeConnectorV2` 与 `AscendStoreConnector`；每 rank 默认注册 `70 GiB` DRAM segment，保留 SSD offload（`ENABLE_SSD=true`，`24 GiB` / LRU），默认 salt 为 `k3-c8-h48-112e-tp4-pdcp2-ddcp4-v1`。
- **D 侧**：TP4/DCP4、`D_HCCL_BUFFSIZE=800`、`D_UTIL=0.90`、`D_MAXBATCH=16384`、`D_MAX_NUM_SEQS=16`、图捕获 `[32, 64]`（对应 3 个投机 token 下 8 / 16 条验证序列），直拉 KV 并开启 prefix caching。
- 两端默认 `MAXLEN=820256`、`BLOCK=1664`、`INTERLEAVE=1664`，加载失败按失败处理。

### 常见验证模式与按需调参

本脚本作为团队公共入口，后续不同测试侧重点可通过 qrun 的 `env` 或 `PD_ENV_FILE` 按需覆盖参数：

- **默认 Store 冒烟（65,536 token × 5）**：清 P 本地 prefix cache 并校验两次 warm 请求的外部命中计数增长。
- **128K 输入 / 1024 输出单请求回归**：显式传 `PD_TEST_CASE=128k_1k`，断言返回 `(131072, 1024)`：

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

- **常用可调参数**：
  - Batch 与并发：`P_MAXBATCH` / `D_MAXBATCH`（或 `MAXBATCH`）、`P_MAX_NUM_SEQS` / `D_MAX_NUM_SEQS`（或 `MAX_NUM_SEQS`）、`P_UTIL` / `D_UTIL`（或 `UTIL`）、`CUDAGRAPH_SIZES`。
  - 拓扑与 Store：`P_DCP`、`DCP`、`BLOCK`、`INTERLEAVE`、`P_HCCL_BUFFSIZE` / `D_HCCL_BUFFSIZE`、`STORE_SEGMENT_SIZE`、`ENABLE_SSD`、`PD_STORE_SALT`。
  - 外部压测客户端（如 AIPerf）：设置 `PD_CLIENT_SCRIPT` 指向保活脚本，并设置 `PD_PROXY_HOST=0.0.0.0`。

## 扩展后续模型（如 K3.1）

新增 K3.1 时，在本目录下创建 `kimi_k3_1/`，放入 `start_prefill.sh` 和 `start_decode.sh`，运行时指定 `MODEL_FAMILY=kimi_k3_1` 并传入对应权重路径即可。更换 checkpoint 时同步核对 `KVMEM_BYTES`、`MAXLEN` 和 `PD_STORE_SALT`。

## 日志与排障

运行目录位于 `outputs/online_pd_benchmark/<时间戳>/` 或 `outputs/online_pd_benchmark_store/<时间戳>/`，启动前会打印全部日志路径：

```bash
cd "$RUN_DIR"
tail -F runner.log prefill/prefill.log decode/decode.log proxy/proxy.log request/client.log
ls request/
```

- 后台任务查看：`qrun-next logs <job-id>`；运行时上限查看：`qrun-next devices`。
- 源码溯源：`runtime/source.sha`、`runtime/import.log`。
- 端口：代理 `7180`、P `7100`（KV `36000`）、D `7101`（KV `36100`）、Master `50088`。P/D 只监听 loopback。
- 其他覆盖：`TOKENIZER_PATH`（缺兼容 tokenizer）、`NIC_NAME`（默认路由网卡）、`CANN_ENV`（CANN 初始化脚本，在 `PD_ENV_FILE` 之前执行）、`PD_READY_TIMEOUT`（启动等待超时，默认 `600` 秒）。
- SSD eviction 需要足够多的不同数据跨过配置的高水位。

## 当前验证边界

本脚本覆盖 C8 P/D 分离式 prefill、128K→1024 端到端链路和 P 侧 Store 外部前缀复用。SSD-only 回读逐字节一致性、C8 与 BF16/C16 精度对照及长时并发性能基准需另行验收；退出阶段的 native allocator 日志不属于请求成功判据。
