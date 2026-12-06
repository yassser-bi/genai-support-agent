import os

from agent.config import Settings
from agent.llm.base import LLMClient


def build_llm(s: Settings) -> LLMClient:
    p = s.llm_provider
    if p in ("openai", "azure_openai", "mistral", "ollama"):
        import openai

        from agent.llm.openai_client import OpenAICompatibleClient

        if p == "azure_openai":
            client = openai.AzureOpenAI(azure_endpoint=s.azure_openai_endpoint, api_version=s.azure_openai_api_version)
        elif p == "mistral":
            client = openai.OpenAI(base_url="https://api.mistral.ai/v1", api_key=os.environ["MISTRAL_API_KEY"])
        elif p == "ollama":
            client = openai.OpenAI(base_url=s.ollama_base_url, api_key="ollama")
        else:
            client = openai.OpenAI()
        return OpenAICompatibleClient(client, s.llm_model, s.temperature, s.max_tokens, name=p)
    if p == "anthropic":
        import anthropic

        from agent.llm.anthropic_client import AnthropicClient

        return AnthropicClient(anthropic.Anthropic(), s.llm_model, s.temperature, s.max_tokens)
    if p == "bedrock":
        import boto3

        from agent.llm.bedrock_client import BedrockClient

        return BedrockClient(boto3.client("bedrock-runtime", region_name=s.aws_region), s.llm_model, s.temperature, s.max_tokens)

    from agent.llm.demo_client import DemoClient

    return DemoClient()
