# sts-rl-2

Ironclad 整局训练的独立重建。首个可复现的起点是 COMBAT49 第 501 轮，每台 128 个环境，四个分片。

## 战斗回放

需要 C++17 和 CMake 3.19 或更新版本。在仓库根目录运行以下命令。测试会用固定种子打出升级战吼，抽牌、选牌、执行余下效果，再结束回合。每一步比对原模拟器记录的合法动作、牌的实体编号、六条随机流和后继状态。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
build/sts-replay tests/warcry.json
```

## 转换 501

使用 Python 3.11。准备四个经过投影的 v1 存档目录，形如 INPUT/rank0/step-000394002432，其中包含 manifest.json、model.zip、learner.pt 和 environment.pt。转换器逐一校验原文件的 SHA-256，仅在所有分片完成校验后发布新目录。输出目录须为新路径。

```sh
uv sync --extra migration
uv run python -m tools.convert501 INPUT OUTPUT
```

四台机器相同的策略和 Adam 只存一份。每个 rank 分别保存在途游戏、观察、局内与学习器随机流、每槽计数和训练进度。读取使用 `sts2.checkpoint.load_rank` 与 `load_parameters`。按训练提交和节点保存的专用材料放在 Git 之外。

## 来源

CPU 游戏核心和动作编码取自 sts-rl 的 1deabe92，保留原 MIT 声明。回放器仅使用游戏规则和战斗动作枚举。移除了十处诊断里对退役搜索器的栈打印，并修正了一个头文件保护宏。JSON 头文件保留 nlohmann 的 MIT 声明。
