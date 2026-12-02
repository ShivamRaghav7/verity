# Verity on a Windows laptop

The local website uses the same **ReasonKE++** checkpoint as the Colab demo, `YukinoKaren/ReasonKE_plus` at revision `ceaedc2ae7c8fed6257953587d991ce550db6106`. It reads the [model configuration](../configs/reasonke-model.json) and loads cached weights. It uses the same approved-memory selector, prompt, response extraction, NF4 double quantization, FP16 computation, greedy decoding, and 4,096-input and 512-new-token limits. The laptop runs the decoder and embeddings on the NVIDIA GPU and the FP16 output projection in system RAM. [Pinned checkpoint](https://huggingface.co/YukinoKaren/ReasonKE_plus/tree/ceaedc2ae7c8fed6257953587d991ce550db6106)

## Start the site

Run this command from the repository folder in PowerShell.

```powershell
.\scripts\run-verity-local.ps1
```

Keep the PowerShell window open. The launcher opens `http://127.0.0.1:8016/` after loading the model. If the same ReasonKE site is already ready, the launcher opens that session. Otherwise, it starts a fresh demo workspace and prints its location. Pass `-Storage "path-to-previous-workspace"` to resume a saved workspace. Press Ctrl+C in the serving terminal to stop the site.

On a laptop where the model is missing, run `.\scripts\run-verity-local.ps1 -Setup` once while online. Setup needs the project's CUDA-enabled `.venv-ml` and downloads approximately 15.2 GB. Once it completes, the normal launch runs offline. Enable the NVIDIA GPU if the laptop is in a power mode that makes it unavailable.

Start the site before presenting and send a short warm-up question before opening a fresh chat. Historical comparison runs both sides separately.

## Walk through a correction

1. In **Knowledge**, click **Approve fictional India handbook**. This installs nine approved facts at revision 9.
2. In **Chat**, ask **Which team owns Kaveri Payment Gateway in release 2?** The original answer is **Bengaluru Platform Team**.
3. In **Knowledge**, click **Draft the example ownership update**, review the source and scope, then click **Approve & replace version**. Revision 10 holds the ownership correction to **Pune Reliability Team**.
4. In a new chat, ask **In which Indian city is the office of the on-call contact for the team that owns Kaveri Payment Gateway in release 2?** The new owner leads to **Arjun Deshmukh**, whose office is in **Hyderabad**. Expand answer evidence to show the supplied facts.
5. On that answer, open **Compare original & corrected**. Choose **Approved memory at a revision**, enter **9**, and click **Run comparison**. The two fresh answers should show **Chennai** at revision 9 and **Hyderabad** at revision 10. The default comparison with no supplied facts cannot reliably answer questions about the fictional handbook.
6. In **Knowledge**, on the active ownership correction, click **Roll back to previous version**. Revision 11 restores the initial owner. Ask the three-hop question again in a new chat to show **Chennai**. The approval and rollback history remains visible.

For an unaffected question, ask which team owns the gateway in **release 1**. It remains **Chennai Legacy Team**. For ordinary conversation, ask **Explain overfitting in two short sentences.**

The fictional entities and corrections are demonstration inputs. Generated answers and retrieved facts remain inspectable in the site.

## Rehearsal check

On December 2, 2026, the RTX 4050 run matched all 14 expected answers on the fictional Kaveri handbook. All 12 consistency checks passed, including rejection of a conflicting approval, isolation of the historical comparison, and atomic rollback to the initial facts. The 12 single-answer website requests had a median of 34.2 seconds (17.5–61.9 seconds). The one two-answer historical comparison took 131.4 seconds. These are laptop rehearsal timings for this workflow.

To run the finite 14-generation ReasonKE rehearsal, launch with a fresh workspace and run the following in a second PowerShell window. The check adds facts and chats to its workspace, so use a separate launch for the panel. Inspect the receipt's outcome counts and consistency checks. The rehearsal uses a single fictional handbook and is separate from the held-out benchmark.

```powershell
.\.venv-chat\Scripts\python.exe -m scripts.verify_india_http --base-url http://127.0.0.1:8016 --output "$env:LOCALAPPDATA\Verity\reasonke-rehearsal.json"
```
