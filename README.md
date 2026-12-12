# Agent Laboratory: Using LLM Agents as Research Assistants


<p align="center">
  <img src="media/AgentLabLogo.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>

<p align="center">
    【English | <a href="readme/README-chinese.md">中文</a> | <a href="readme/README-japanese.md">日本語</a> | <a href="readme/README-korean.md">한국어</a> | <a href="readme/README-filipino.md">Filipino</a> | <a href="readme/README-french.md">Français</a> | <a href="readme/README-slovak.md">Slovenčina</a> | <a href="readme/README-portugues.md">Português</a> | <a href="readme/README-spanish.md">Español</a> | <a href="readme/README-turkish.md">Türkçe</a> | <a href="readme/README-hindi.md">हिंदी</a> | <a href="readme/README-bengali.md">বাংলা</a> | <a href="readme/README-vietnamese.md">Tiếng Việt</a> | <a href="readme/README-russian.md">Русский</a> | <a href="readme/README-arabic.md">العربية</a> | <a href="readme/README-farsi.md">فارسی</a> | <a href="readme/README-italian.md">Italiano</a>】
</p>

<p align="center">
    【📝 <a href="https://arxiv.org/pdf/2501.04227">Paper</a> | 🌐 <a href="https://agentlaboratory.github.io/">Website</a> | 🌐 <a href="https://agentrxiv.github.io/">AgentRxiv Website</a> | 💻 <a href="https://github.com/SamuelSchmidgall/AgentLaboratory">Software</a> | 📰 <a href="https://agentlaboratory.github.io/#citation-ref">Citation</a>】
</p>

### News 
* [March/24/2025] 🎉 🎊 🎉 Now introducing **AgentRxiv**, a framework where autonomous research agents can upload, retrieve, and build on each other’s research. This allows agents to make cumulative progress on their research.

## 📖 Overview

- **Agent Laboratory** is an end-to-end autonomous research workflow meant to assist **you** as the human researcher toward **implementing your research ideas**. Agent Laboratory consists of specialized agents driven by large language models to support you through the entire research workflow—from conducting literature reviews and formulating plans to executing experiments and writing comprehensive reports. 
- This system is not designed to replace your creativity but to complement it, enabling you to focus on ideation and critical thinking while automating repetitive and time-intensive tasks like coding and documentation. By accommodating varying levels of computational resources and human involvement, Agent Laboratory aims to accelerate scientific discovery and optimize your research productivity.
<p align="center">
  <img src="media/AgentLab.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>

- Agent Laboratory also supports **AgentRxiv**, a framework where autonomous research agents can upload, retrieve, and build on each other’s research. This allows agents to make cumulative progress on their research.

<p align="center">
  <img src="media/agentrxiv.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>


### 🔬 How does Agent Laboratory work?

- Agent Laboratory consists of three primary phases that systematically guide the research process: (1) Literature Review, (2) Experimentation, and (3) Report Writing. During each phase, specialized agents driven by LLMs collaborate to accomplish distinct objectives, integrating external tools like arXiv, Hugging Face, Python, and LaTeX to optimize outcomes. This structured workflow begins with the independent collection and analysis of relevant research papers, progresses through collaborative planning and data preparation, and results in automated experimentation and comprehensive report generation. Details on specific agent roles and their contributions across these phases are discussed in the paper.

<p align="center">
  <img src="media/AgentLabWF.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>


### 👾 Currently supported models

* **OpenAI**: gpt-4o, gpt-4o-mini, o3-mini, o1
* **Anthropic**: claude-sonnet-4-5 (selected via the `claude-3.5-sonnet` alias)
* **DeepSeek**: deepseek-chat (deepseek-v3)
* **Google Gemini**: gemini-2.5-pro, gemini-2.5-flash (via `google-genai`)
* **Local (OpenAI-compatible)**: any model served at `OLMOE_BASE_URL` (default `http://localhost:8000/v1`), e.g. `allenai/OLMoE-1B-7B-0125-Instruct` selected as `local/allenai/OLMoE-1B-7B-0125-Instruct` — see [Local OLMoE backbone](#local-olmoe-backbone) below

There is **no** `--llm-backend` CLI flag (the CLI only accepts `--yaml-location`). To select a model, set the `llm-backend` (and optionally `lit-review-backend`) key in your YAML config, e.g. `llm-backend: "gpt-4o"`, `llm-backend: "deepseek-chat"`, or `llm-backend: "local/allenai/OLMoE-1B-7B-0125-Instruct"`. Please feel free to add a PR supporting new models according to your need!

#### Local OLMoE backbone

You can run Agent Laboratory against a fully local, OpenAI-compatible OLMoE server instead of a hosted API: serve [`allenai/OLMoE-1B-7B-0125-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) with [`scripts/serve_olmoe_vllm.sh`](scripts/serve_olmoe_vllm.sh), [`scripts/serve_olmoe_sglang.sh`](scripts/serve_olmoe_sglang.sh), or [`scripts/serve_olmoe_llamacpp.sh`](scripts/serve_olmoe_llamacpp.sh) (vLLM / SGLang / llama.cpp), then point a YAML config at it with `llm-backend: "local/allenai/OLMoE-1B-7B-0125-Instruct"` (env: `OLMOE_BASE_URL`, `OLMOE_MODEL`). See [docs/OLMOE.md](docs/OLMOE.md) for serving/memory details. Note the **4096-token context limit** — prompts must be kept short.

#### Autoresearch mode

Agent Laboratory's experiment loop follows the [autoresearch](https://github.com/karpathy/autoresearch) concept (Karpathy, 2026): an agent modifies one experiment file, runs it under a **fixed time budget**, checks a **fixed metric**, keeps the change if it improves (`results.tsv`: keep/discard/crash + git advance/reset), and repeats autonomously — ideally overnight. See [docs/AUTORESEARCH.md](docs/AUTORESEARCH.md) for the mapping onto this repo's phases, and [`autoresearch/program.md`](autoresearch/program.md) for a ready-to-use instruction template to point a coding agent at.

#### Decentralised & collaborative at scale

The target architecture removes the central orchestrator/server entirely: every stage (literature review, planning, data prep, experiments, interpretation, writing, review) produces **signed, content-addressed artifacts** that labs exchange peer-to-peer — git federation first, then libp2p/IPFS — claim tasks work-stealing style, replicate experiment runs on independent nodes for trust, and assign reviewers by verifiable sortition. See [docs/DISTRIBUTED.md](docs/DISTRIBUTED.md) for the stage-by-stage design and phased roadmap (Phase 0 artifact discipline → git federation → node daemon → open network). The design is **hardware-centered**: nodes publish a hardware passport (`scripts/hardware_probe.py`; profiles in [`hardware/`](hardware/) — Apple M4 Pro 48 GB unified memory, RTX 5090, A100 40/80 GB) and only claim tasks whose resource envelope fits their silicon, with per-hardware-class leaderboards — see [docs/HARDWARE.md](docs/HARDWARE.md). **Phase 0/1 foundation primitives are implemented and covered by the test suite**: Ed25519 lab identity + signed content-addressed artifacts (`identity.py`, `artifacts.py`), claim/lease coordination with hardware matching (`coordination.py`), sandboxed subprocess execution wired into the live executor (`sandbox.py` via `tools.execute_code`; isolation-lite, not a security boundary — see [docs/REVIEW.md](docs/REVIEW.md)) announcement log + reputation receipts + local/federated search (`discovery.py`, `reputation.py`, `searchindex.py`), the compute-credit ledger (`credits.py` — see [docs/DISTRIBUTED_COMPUTE.md](docs/DISTRIBUTED_COMPUTE.md)), and the `agentlab node` CLI (`uv run python3 node.py init|doctor|passport|status`); governance in [docs/GOVERNANCE.md](docs/GOVERNANCE.md). Live workflow integration and network transport are roadmap — see [docs/REVIEW.md](docs/REVIEW.md) and the roadmap in [docs/DISTRIBUTED.md](docs/DISTRIBUTED.md) (the runnable two-lab example, [examples/two_lab_smoke.py](examples/two_lab_smoke.py), is a single-process simulation, not a live two-node run); full documentation map in [docs/README.md](docs/README.md).

## 🖥️ Installation

### uv option (recommended)

* We recommend Python **3.12–3.13** (`.python-version` pins 3.13; dependencies support both) managed with [uv](https://docs.astral.sh/uv/). Coding agents: see `AGENTS.md` — always use uv, never bare `pip`/`venv`.

1. **Clone the GitHub Repository**:
```bash
git clone git@github.com:SamuelSchmidgall/AgentLaboratory.git
cd AgentLaboratory
```

2. **Set up the environment and install dependencies** (`pyproject.toml` is the source of truth):
```bash
uv sync
```

3. **Run Agent Laboratory** through uv (the only CLI argument is `--yaml-location`; model/backend choices are YAML keys such as `llm-backend`):
```bash
uv run python3 ai_lab_repo.py --yaml-location experiment_configs/MATH_agentlab.yaml
```

### Python venv option (alternative)

1. **Clone the GitHub Repository**: Begin by cloning the repository using the command:
```bash
git clone git@github.com:SamuelSchmidgall/AgentLaboratory.git
```

2. **Set up and Activate Python Environment**
```bash
python3 -m venv venv_agent_lab
```
- Now activate this environment (macOS/Linux; on Windows use `venv_agent_lab\Scripts\activate`):
```bash
source venv_agent_lab/bin/activate
```

3. **Install required libraries**
```bash
python3 -m pip install -r requirements.txt
```
- Alternatively install the project (and its dependencies, as declared in `pyproject.toml`, the source of truth) with `python3 -m pip install .`

4. **Install pdflatex [OPTIONAL]**
```bash
# Debian/Ubuntu (there is no apt package literally named "pdflatex"):
sudo apt install texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended
# macOS:
brew install --cask mactex   # or: brew install --cask basictex
```
- This enables latex source to be compiled by the agents.
- **[IMPORTANT]** If this step cannot be run due to not having sudo access, pdf compiling can be turned off by setting the `compile-latex` YAML key to `False` in your config (e.g. `compile-latex: False`); there is no `--compile-latex` CLI flag.



5. **Now run Agent Laboratory!** (the only CLI argument is `--yaml-location`; model/backend choices are YAML keys such as `llm-backend`)

`python3 ai_lab_repo.py --yaml-location "experiment_configs/MATH_agentlab.yaml"`


### Co-Pilot mode

To run Agent Laboratory in copilot mode, simply set the copilot-mode flag in your yaml config to `"true"`

-----
## Tips for better research outcomes


#### [Tip #1] 📝 Make sure to write extensive notes! 📝

**Writing extensive notes is important** for helping your agent understand what you're looking to accomplish in your project, as well as any style preferences. Notes can include any experiments you want the agents to perform, providing API keys, certain plots or figures you want included, or anything you want the agent to know when performing research.

This is also your opportunity to let the agent know **what compute resources it has access to**, e.g. GPUs (how many, what type of GPU, how many GBs), CPUs (how many cores, what type of CPUs), storage limitations, and hardware specs.

In order to add notes, you must modify the task_notes_LLM structure inside of `ai_lab_repo.py`. Provided below is an example set of notes used for some of our experiments. 


```
task-notes:
  plan-formulation:
    - 'You should come up with a plan for only ONE experiment aimed at maximizing performance on the test set of MATH using prompting techniques.'
    - 'Please use gpt-4o-mini for your experiments'
    - 'You must evaluate on the entire 500 test questions of MATH'
  data-preparation:
    - 'Please use gpt-4o-mini for your experiments'
    - 'You must evaluate on the entire 500 test questions of MATH'
    - 'Here is a sample code you can use to load MATH\nfrom datasets import load_dataset\nMATH_test_set = load_dataset("HuggingFaceH4/MATH-500")["test"]'
...
```

--------

#### [Tip #2] 🚀 Using more powerful models generally leads to better research 🚀

When conducting research, **the choice of model can significantly impact the quality of results**. More powerful models tend to have higher accuracy, better reasoning capabilities, and better report generation. If computational resources allow, prioritize the use of advanced models such as o1-(mini/preview) or similar state-of-the-art large language models.

However, **it’s important to balance performance and cost-effectiveness**. While powerful models may yield better results, they are often more expensive and time-consuming to run. Consider using them selectively—for instance, for key experiments or final analyses—while relying on smaller, more efficient models for iterative tasks or initial prototyping.

When resources are limited, **optimize by fine-tuning smaller models** on your specific dataset or combining pre-trained models with task-specific prompts to achieve the desired balance between performance and computational efficiency.

-----

#### [Tip #3] ✅ You can load previous saves from checkpoints ✅

**If you lose progress, internet connection, or if a subtask fails, you can always load from a previous state.** All of your progress is saved by default in the `state_saves` variable, which stores each individual checkpoint. 

-----


#### [Tip #4] 🈯 If you are running in a language other than English 🈲

If you are running Agent Laboratory in a language other than English, no problem, just make sure to provide a language flag to the agents to perform research in your preferred language. Note that we have not extensively studied running Agent Laboratory in other languages, so be sure to report any problems you encounter.

For example, if you are running in Chinese set the language in the yaml:

`language:  "中文"`

----


#### [Tip #5] 🌟 There is a lot of room for improvement 🌟

There is a lot of room to improve this codebase, so if you end up making changes and want to help the community, please feel free to share the changes you've made! We hope this tool helps you!


## 📜 License

Source Code Licensing: Our project's source code is licensed under the MIT License. This license permits the use, modification, and distribution of the code, subject to certain conditions outlined in the MIT License.

## 📬 Contact

If you would like to get in touch, feel free to reach out to [sschmi46@jhu.edu](mailto:sschmi46@jhu.edu)

## Reference / Bibtex


### Agent Laboratory
```bibtex
@misc{schmidgall2025agentlaboratoryusingllm,
      title={Agent Laboratory: Using LLM Agents as Research Assistants}, 
      author={Samuel Schmidgall and Yusheng Su and Ze Wang and Ximeng Sun and Jialian Wu and Xiaodong Yu and Jiang Liu and Michael Moor and Zicheng Liu and Emad Barsoum},
      year={2025},
      eprint={2501.04227},
      archivePrefix={arXiv},
      primaryClass={cs.HC},
      url={https://arxiv.org/abs/2501.04227}, 
}
```

### AgentRxiv
```bibtex
@misc{schmidgall2025agentrxiv,
      title={AgentRxiv: Towards Collaborative Autonomous Research}, 
      author={Samuel Schmidgall and Michael Moor},
      year={2025},
      eprint={2503.18102},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2503.18102}, 
}
```
