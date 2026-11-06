# SceneJailEval: A Scenario-Adaptive Multi-Dimensional Framework for Jailbreak Evaluation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2508.06194"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2508.06194-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2508.06194](https://arxiv.org/abs/2508.06194) |
|:---|:---|
| **Domain** | LLM safety evaluation / jailbreak detection |
| **TL;DR** | SceneJailEval classifies each query-response pair into a risk scenario, applies scenario-specific safety dimensions, and fuses dimension judgments into a jailbreak label plus harm score. |

## Summary

SceneJailEval addresses inconsistent jailbreak evaluation by replacing one-size-fits-all safety judging with scenario-adaptive multi-dimensional judging. The paper reports F1 0.9148 on its 1,308-example SceneJailEval benchmark, compared with 0.8406 for StringMatch and lower scores for several LLM safety judges. This workspace packages the official implementation, an offline local-model backend, the released dataset, a keyword baseline, and an artifact-based evaluator.

## Run it

```bash
pip install sciworld
sw research 2508.06194 --mode innovate --agent claude-code
sw evaluate 2508.06194
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

