# Reflection Agent

A small LangGraph agent that improves a CV bullet point. One prompt writes the bullet, a second prompt reviews it, and the writer revises it. It runs on a local model, so no API key is needed.

## How it works

```mermaid
graph TD;
    start([start]) --> generate;
    generate -.-> reflect;
    reflect --> generate;
    generate -.-> stop([end]);
```

- **State:** a list of messages, combined with `add_messages`.
- **generate:** writes or revises the bullet.
- **reflect:** reviews the latest draft against the original facts.
- **Stop rule:** the loop ends after two reviews.

## Tools

Python 3.13, LangGraph, LangChain, Ollama (Qwen3 8B), uv.

## Run it

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/), then:

```bash
ollama pull qwen3:8b
uv run main.py
```

To try your own bullet, edit the message in `main.py`.

## Limitations

A small local model does not always follow instructions. For example, the reviewer may rewrite the bullet although the prompt asks it not to. Check the result against your real experience before using it.
