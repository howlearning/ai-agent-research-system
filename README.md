# 🤖 AI Agent 驱动的科研与工程开发系统

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 项目简介

一个面向 **科研与工程场景** 的 **AI Agent 驱动开发系统**，主要用于提升小样本学习（Few-shot Image Classification）相关实验的研发效率。基于**多 Agent 协作架构**，结合 **Claude Code** 作为开发接口，以 **DeepSeek、MiniMax、MiMo** 模型作为底层推理引擎。

### 🎯 核心痛点

科研代码迭代过程中存在大量重复性工作：
- 模型结构调整频繁，手动修改效率低
- 实验配置修改繁琐，容易出错
- 日志分析依赖人工，异常发现滞后
- 论文复现调试成本高

### 💡 解决方案

通过 **"任务分解 → 多 Agent 协作 → 结果验证 → 反馈优化"** 的闭环机制，实现实验迭代效率 **提升约 60%**，尤其在模型调参与错误定位方面效果显著。

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🤖 **多 Agent 协作架构** | 4 个专业化 Agent 协同工作，覆盖代码生成到实验分析全流程 |
| 🎯 **专注 Few-shot Learning** | 原生支持 ProtoNet、FRN 等小样本学习模型 |
| 🔌 **多模型支持** | 集成 Claude、DeepSeek、MiniMax、MiMo 四种推理引擎 |
| ⚡ **异步消息驱动** | 基于 Redis 的消息总线，支持 Agent 间高效通信 |
| 🐳 **容器化部署** | Docker 一键部署，开箱即用 |
| 📊 **实验追踪** | 自动记录实验配置、训练日志和分析报告 |
| 📝 **代码自动生成** | 根据任务描述自动生成模型代码和实验脚本 |

---

## 🏗️ 技术栈

### 核心框架
| 技术 | 用途 |
|------|------|
| **Python 3.9+** | 开发语言 |
| **FastAPI** | REST API 服务 |
| **Redis** | 消息总线 / Agent 间通信 |
| **Pydantic** | 数据模型与配置校验 |
| **Docker** | 容器化部署 |

### AI 模型适配器
| 模型 | 适配器 | 特点 |
|------|--------|------|
| **Claude** | `ClaudeAdapter` | 高质量代码生成与对话 |
| **DeepSeek** | `DeepSeekAdapter` | 高性价比，中文优化 |
| **MiniMax** | `MiniMaxAdapter` | 低延迟，多任务支持 |
| **MiMo** | `MiMoAdapter` | 科研优化，长上下文支持 |

### 主要依赖
```
fastapi / uvicorn / pydantic / redis / aiohttp /
anthropic / openai / pyyaml / structlog
```

---

## 🧠 系统架构

````
┌─────────────────────────────────────────────────────┐
│                    用户接口层                         │
│    REST API          CLI          YAML 配置          │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                   消息总线层                          │
│              Redis Message Bus                       │
│          (发布/订阅 / 请求-响应)                     │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                     Agent 层                         │
│  ┌────────────────┐  ┌────────────────────────────┐ │
│  │ Code           │  │ Experiment Orchestration   │ │
│  │ Generation     │  │ Agent                      │ │
│  │   - 代码生成    │  │   - 实验配置生成           │ │
│  │   - 模型重构    │  │   - 训练调度              │ │
│  │   - 代码审查    │  │   - 资源管理              │ │
│  └────────────────┘  └────────────────────────────┘ │
│  ┌────────────────┐  ┌────────────────────────────┐ │
│  │ Log Analysis   │  │ Research Assistant         │ │
│  │ Agent          │  │ Agent                      │ │
│  │   - 日志解析    │  │   - 论文分析              │ │
│  │   - 异常检测    │  │   - 实验建议              │ │
│  │   - 可视化      │  │   - 文档生成              │ │
│  └────────────────┘  └────────────────────────────┘ │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                  模型适配器层                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │  Claude  │ │ DeepSeek │ │ MiniMax  │ │  MiMo  │ │
│  └──────────┘ └──────────┘ └──────────┘ └────────┘ │
└─────────────────────────────────────────────────────┘
````

### 四大 Agent

#### 1. 🔧 Code Generation Agent
基于任务描述自动生成或修改模型代码：
- 生成 ProtoNet / FRN 模型代码
- 支持代码结构重构
- 提供代码质量检查
- 自动添加注释和类型提示

#### 2. 🧪 Experiment Orchestration Agent
自动管理实验全流程：
- 生成训练配置（5-way 5-shot / 10-way 5-shot）
- 调度训练流程
- 监控实验进度
- 实验版本管理

#### 3. 📊 Log Analysis Agent
智能日志分析引擎：
- 解析训练日志（loss/accuracy/convergence）
- 自动识别异常（梯度爆炸、协方差矩阵奇异等）
- 生成分析报告
- 性能指标可视化

#### 4. 📚 Research Assistant Agent
科研辅助工具：
- 论文内容解析
- 实验改进建议生成
- 技术文档自动编写
- 研究趋势分析

---

## 📦 项目结构

```
ai-agent-research-system/
│
├── src/                              # 源代码
│   ├── agents/                       # Agent 实现
│   │   ├── base.py                   #   BaseAgent 基类
│   │   ├── code_generation/          #   代码生成 Agent
│   │   ├── experiment_orchestration/ #   实验编排 Agent
│   │   ├── log_analysis/             #   日志分析 Agent
│   │   └── research_assistant/       #   研究助手 Agent
│   │
│   ├── core/                         # 核心模块
│   │   ├── message_bus/              #   消息总线(Redis)
│   │   ├── model_adapters/           #   模型适配器
│   │   │   ├── base.py               #     适配器基类
│   │   │   ├── claude_adapter.py     #     Claude 适配器
│   │   │   ├── deepseek_adapter.py   #     DeepSeek 适配器
│   │   │   ├── minimax_adapter.py    #     MiniMax 适配器
│   │   │   ├── mimo_adapter.py       #     MiMo 适配器
│   │   │   └── factory.py            #     适配器工厂
│   │   ├── config/                   #   配置管理器
│   │   └── utils/                    #   工具函数和模型
│   │
│   ├── api/                          # REST API 服务
│   │   ├── main.py                   #   FastAPI 入口
│   │   └── routes/                   #   路由
│   │       ├── agents.py             #     Agent 路由
│   │       ├── experiments.py        #     实验路由
│   │       └── models.py             #     模型路由
│   │
│   └── experiments/                  # 实验配置模板
│       ├── prototnet/                #   ProtoNet 配置
│       └── frn/                      #   FRN 配置
│
├── configs/                          # 外部配置文件
│   ├── agents/                       #   Agent 配置
│   ├── models/                       #   模型配置
│   └── experiments/                  #   实验配置
│
├── tests/                            # 测试用例
├── docs/                             # 文档
├── examples/                         # 使用示例
├── scripts/                          # 部署脚本
│
├── Dockerfile                        # Docker 构建
├── docker-compose.yml                # Docker Compose
├── requirements.txt                  # Python 依赖
├── setup.py                          # 安装配置
└── LICENSE                           # MIT 许可证
```

---

## 🚀 快速开始

### 环境要求

| 依赖 | 版本 |
|------|------|
| Python | 3.9+ |
| Redis | 6.0+（可选，消息总线用） |

### 1️⃣ 克隆项目

```bash
git clone https://github.com/your-username/ai-agent-research-system
cd ai-agent-research-system
```

### 2️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

### 3️⃣ 配置模型

编辑 `configs/models/` 下的配置文件，添加 API 密钥：

```yaml
# configs/models/deepseek.yaml
name: deepseek
api_key: "your-deepseek-api-key"
endpoint: "https://api.deepseek.com"
model: "deepseek-chat"
```

> **💡 提示**: 至少配置一个模型即可运行。MiMo 适配器已预置，方便申请小米百万 Token 计划后直接使用。

### 4️⃣ 启动服务

#### 方式一：直接启动（推荐调试）

```bash
# 启动 API 服务
uvicorn src.api.main:app --reload --port 8000

# 访问 API 文档
# http://localhost:8000/docs
```

#### 方式二：Docker 启动（推荐生产）

```bash
docker-compose up -d
```

### 5️⃣ 验证服务

```bash
# 健康检查
curl http://localhost:8000/health

# 查看支持的模型
curl http://localhost:8000/api/v1/models/

# 创建任务
curl -X POST http://localhost:8000/api/v1/agents/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "type": "code_generation",
    "description": "生成 ProtoNet 模型代码",
    "requirements": ["实现 5-way 5-shot 分类"]
  }'
```

---

## 📖 使用示例

### 使用 Python API

```python
import asyncio
from src.core.message_bus import RedisMessageBus
from src.core.config import ConfigManager
from src.agents.code_generation import CodeGenerationAgent

async def main():
    # 1. 初始化消息总线
    message_bus = RedisMessageBus()
    await message_bus.connect()
    
    # 2. 加载配置
    config_manager = ConfigManager()
    agent_config = config_manager.load_config("agents", "code_generation")
    
    # 3. 创建 Agent
    agent = CodeGenerationAgent(
        agent_id="code_gen_001",
        message_bus=message_bus,
        config=agent_config
    )
    
    # 4. 执行任务
    result = await agent.handle_task(...)
    print(f"Result: {result.success}")

asyncio.run(main())
```

### 运行示例脚本

```bash
# 运行基本使用示例
python examples/basic_usage.py

# 运行 ProtoNet 实验示例
python examples/prototnet_experiment.py
```

---

## 🌐 API 文档

| 方法 | 端点 | 说明 |
|------|------|------|
| `GET` | `/` | 根路径，返回 API 信息 |
| `GET` | `/health` | 健康检查 |
| `POST` | `/api/v1/agents/tasks` | 创建任务 |
| `GET` | `/api/v1/agents/tasks/{id}` | 查询任务状态 |
| `GET` | `/api/v1/agents/stats` | Agent 统计信息 |
| `GET` | `/api/v1/experiments/` | 实验列表 |
| `POST` | `/api/v1/experiments/` | 创建实验 |
| `GET` | `/api/v1/experiments/{id}` | 实验详情 |
| `GET` | `/api/v1/models/` | 模型列表 |
| `GET` | `/api/v1/models/{id}/health` | 模型健康检查 |

> 完整 API 文档：启动服务后访问 `http://localhost:8000/docs`

---

## 📈 性能数据

| 指标 | 数值 |
|------|------|
| 每日 Token 消耗 | ~200 万 |
| 实验迭代效率提升 | **60%** |
| 主要优化场景 | 模型调参 / 错误定位 |
| 支持模型数 | 4 种（可扩展） |

---

## 🛤️ 未来计划

- [ ] 接入 MiMo 模型进行推理优化
- [ ] 探索在多模态任务中的扩展能力
- [ ] 优化 Agent 协作效率
- [ ] 添加更多小样本学习模型支持
- [ ] 支持分布式实验调度

---

## 📄 许可证

本项目基于 [MIT License](LICENSE) 开源。

## 🤝 贡献

欢迎参与贡献！如果您有任何建议或问题，请提交 Issue 或 Pull Request。

---

> **申请小米 MiMo 百万 Token 计划**：本项目已预留 MiMo 适配器，配置 API 密钥后即可直接使用。适合作为技术能力证明展示。
