# Third-party integration

## miiflow-agent 2.0.1

- Source: https://github.com/MiiFlow/miiflow-agent
- Integration: installed dependency, ReAct Agent runtime, tool decorators, stream events and custom ModelClient interface.
- License: MIT. The upstream package is used as a dependency; its source has not been copied into this repository.

```text
MIT License

Copyright (c) 2024 Miiflow

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## LangGraph and SQLite checkpoint integration

- Source: https://github.com/langchain-ai/langgraph
- Installed runtime: langgraph 1.2.25 and langgraph-checkpoint-sqlite 3.1.3.
- Used for asynchronous typed analysis nodes, conditional quality/repair routing and native persistent checkpoints.
- Upstream packages retain their MIT license and bundled notices. No upstream source code was copied into the project.

## Architectural reference

https://github.com/Zhongye1/KnowAgenticRAG was considered as a reference for separating conversations, document storage and retrieval tools. Its source code is not included, and its infrastructure is not a runtime dependency of this implementation.

Other Python and npm dependencies retain their respective licenses. In particular, PyMuPDF is distributed under AGPL/commercial licensing; the miiflow MIT notice does not replace the licenses of other dependencies. Review dependency licenses when redistributing an application or container image.
