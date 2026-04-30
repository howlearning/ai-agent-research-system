# 快速开始指南

## 环境要求

- Python 3.9+
- Docker & Docker Compose
- Redis

## 安装步骤

### 1. 克隆项目
```bash
git clone <repository-url>
cd ai-agent-research-system
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置模型
```bash
# 复制配置模板
cp configs/models/claude.yaml.example configs/models/claude.yaml

# 编辑配置，添加 API 密钥
vim configs/models/claude.yaml
```

### 4. 启动服务
```bash
# 使用 Docker Compose（推荐）
./scripts/start.sh

# 或手动启动
python -m src.api.main
```

## 使用示例

### 基本使用
```python
from src.core.message_bus import RedisMessageBus
from src.agents.code_generation import CodeGenerationAgent

# 初始化
message_bus = RedisMessageBus()
await message_bus.connect()

agent = CodeGenerationAgent("agent_001", message_bus, config)

# 创建任务
task = Task(
    id="task_001",
    type=AgentType.CODE_GENERATION,
    description="生成 ProtoNet 模型代码",
    requirements=["实现 5-way 5-shot 分类"]
)

# 执行任务
result = await agent.handle_task(task, context)
```

### API 使用
```bash
# 创建任务
curl -X POST "http://localhost:8000/api/v1/agents/tasks" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "code_generation",
    "description": "生成代码",
    "requirements": ["要求1", "要求2"]
  }'

# 查看任务状态
curl "http://localhost:8000/api/v1/agents/tasks/task_001"
```

## 项目结构
```
ai-agent-research-system/
├── src/
│   ├── agents/           # Agent 实现
│   ├── core/             # 核心模块
│   ├── api/              # REST API
│   └── experiments/      # 实验模板
├── configs/              # 配置文件
├── tests/                # 测试用例
├── docs/                 # 文档
└── examples/             # 示例代码
```

## 常见问题

### 1. Redis 连接失败
检查 Redis 是否启动：
```bash
docker ps | grep redis
```

### 2. 模型 API 调用失败
检查配置文件中的 API 密钥是否正确。

### 3. 权限问题
确保对 data 和 generated_code 目录有写入权限。
