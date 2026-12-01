# Verity on a Windows laptop

The local website uses the same **Qwen2.5-7B-Instruct** checkpoint as the benchmark, revision `a09a35458c702b33eeacc393d103063234e8bc28`. It reads the pinned [benchmark model configuration](../configs/instruction-model.json) and loads cached weights. The CUDA demo uses NF4 double quantization and FP16 computation, with the input embedding and output projection tables staged from system RAM. Laptop timing and the walkthrough are separate from the published T4 benchmark. [Official pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)

## Start the site

Run this command from the repository folder in PowerShell.

```powershell
.\scripts\run-verity-local.ps1
```

Keep the PowerShell window open. The launcher opens `http://127.0.0.1:8016/` after loading the model. Each launch opens a fresh demo workspace to make rehearsal repeatable. The terminal prints its location. Pass `-Storage "path-to-previous-workspace"` to resume a saved workspace. Press Ctrl+C to stop the site.

On a laptop where the model is missing, run `.\scripts\run-verity-local.ps1 -Setup` once while online. Setup needs the project's CUDA-enabled `.venv-ml` and downloads approximately 15.2 GB. Once it completes, the normal launch runs offline. If the GPU is unavailable, `-Cpu` selects the same checkpoint on the CPU. Rehearse that mode separately before presenting.

On the tested RTX 4050, loading the cached model took 63 seconds. The first factual reply took 17 seconds, the remaining factual generations took about 3–6 seconds each, and the two-answer historical comparison took 5.8 seconds. The longer ordinary-chat reply took 41 seconds. Start the site before presenting and send a short warm-up question before opening a fresh chat.

## Walk through a correction

1. In **Knowledge**, click **Approve fictional India handbook**. This installs nine approved facts at revision 9.
2. In **Chat**, ask **Which team owns Kaveri Payment Gateway in release 2?** The original answer is **Bengaluru Platform Team**.
3. In **Knowledge**, click **Draft the example ownership update**, review the source and scope, then click **Approve & replace version**. Revision 10 holds the ownership correction to **Pune Reliability Team**.
4. In a new chat, ask **In which Indian city is the office of the on-call contact for the team that owns Kaveri Payment Gateway in release 2?** The new owner leads to **Arjun Deshmukh**, whose office is in **Hyderabad**. Expand answer evidence to show the supplied facts.
5. On that answer, open **Compare original & corrected**. Choose **Approved memory at a revision**, enter **9**, and click **Run comparison**. The two fresh answers should show **Chennai** at revision 9 and **Hyderabad** at revision 10. The default comparison with no supplied facts cannot reliably answer questions about the fictional handbook.
6. In **Knowledge**, on the active ownership correction, click **Roll back to previous version**. Revision 11 restores the initial owner. Ask the three-hop question again in a new chat to show **Chennai**. The approval and rollback history remains visible.

For an unaffected question, ask which team owns the gateway in **release 1**. It remains **Chennai Legacy Team**. For ordinary conversation, ask **Explain overfitting in two short sentences.**

The fictional entities and corrections are demonstration inputs. Generated answers and retrieved facts remain inspectable in the site.

The laptop selector requires a lexical question match before supplying approved memory. Greetings and unrelated questions can use Qwen without that memory. For an explicit linked question with only the first fact available, Verity can identify the supporting question it needs and ask for it. The interface labels this as a rule-based clarification. Supported answers still come from Qwen.

## Rehearsal check

On December 1, 2026, all eight factual outputs in the local check matched their expected values, and an additional ordinary-chat request produced a response. The conflict left revision 9 unchanged, historical comparison read revisions 9 and 10, and rollback restored the original nine facts at revision 11.

The corrected laptop setup also passed a replay of the reported failure on a copy of the user's workspace. The hypothetical correction applied to direct and paraphrased questions, a Pakistan question answered from Qwen without the India correction, and two incomplete linked questions requested their missing facts. Adding a fictional supporting fact let Qwen answer the completed two-hop question. These checks use the serving setup, separate from the frozen benchmark.

To repeat the check, launch with a fresh workspace and run the following in a second PowerShell window. The check adds facts and chats to that workspace, so use a separate launch for the panel.

```powershell
.\.venv-chat\Scripts\python.exe -m scripts.verify_local_qwen_demo --output runtime/local-rehearsal.json --conversation
```
