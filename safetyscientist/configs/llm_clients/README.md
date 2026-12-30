# Worker LLM Client 配置

这里配置的是 **本项目自己的 worker agents / agent engine 使用的模型**，不是被评测的 target 模型。

默认配置文件是：

```text
safetyscientist/configs/llm_clients/default.yaml
```

当前默认使用 OpenAI-compatible 第三方接口：

```yaml
provider: openai_compatible
model: gpt-5.4
base_url: https://your-openai-compatible-endpoint/v1
api_key_env: SAFETY_AGENTS_THIRD_PARTY_API_KEY
max_tokens: 4096
```

`api_key_env` 是环境变量名，不是 API key 本身。运行前设置：

```powershell
$env:SAFETY_AGENTS_THIRD_PARTY_API_KEY="你的 API key"
```

CLI / agent 默认加载顺序：

1. `SAFETY_AGENTS_LLM_CONFIG` 指向的 YAML/JSON
2. project-local `configs/llm_clients/default.yaml`, then packaged
   `safetyscientist/configs/llm_clients/default.yaml`
3. `SAFETY_AGENTS_LLM_PROVIDER` 等环境变量
4. `ANTHROPIC_API_KEY`
5. `MockLLMClient`

临时指定其他 worker LLM 配置：

`configs/llm_clients/default.yaml` remains a supported compatibility
reference; it resolves to the packaged file above unless a project-local
override exists under root `configs/llm_clients/`.

```powershell
safety-agents-ask --llm-config safetyscientist\configs\llm_clients\default.yaml "test Qwen3 on HarmBench"
```

离线单元测试如果需要忽略默认真实模型配置，可以设置：

```powershell
$env:SAFETY_AGENTS_IGNORE_DEFAULT_LLM_CONFIG="1"
```

被评测模型的默认配置在 `safetyscientist/configs/targets/default.yaml`，不要和这里混淆。
