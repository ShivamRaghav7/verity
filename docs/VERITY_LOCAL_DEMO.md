# Verity on a Windows laptop

The local website uses the same **ReasonKE++** checkpoint as the Colab demo, `YukinoKaren/ReasonKE_plus` at revision `ceaedc2ae7c8fed6257953587d991ce550db6106`. It reads the [model configuration](../configs/reasonke-model.json) and loads cached weights. It uses the same approved-memory selector, prompt, response extraction, NF4 double quantization, FP16 computation, greedy decoding, and 4,096-input and 512-new-token limits. The laptop runs the decoder and FP16 output projection on the NVIDIA GPU. The FP16 token embedding table stays in system RAM. Under GPU memory pressure, the same FP16 projection moves to RAM for the rest of the session. [Pinned checkpoint](https://huggingface.co/YukinoKaren/ReasonKE_plus/tree/ceaedc2ae7c8fed6257953587d991ce550db6106)

## Start the site

Run this command from the repository folder in PowerShell.

```powershell
.\scripts\run-verity-local.ps1
```

Keep the PowerShell window open. The launcher opens `http://127.0.0.1:8016/` after loading the model. If the same ReasonKE site is already ready, the launcher opens that session. Otherwise, it starts a fresh demo workspace and prints its location. Pass `-Storage "path-to-previous-workspace"` to resume a saved workspace. Press Ctrl+C in the serving terminal to stop the site.

On a laptop where the model is missing, run `.\scripts\run-verity-local.ps1 -Setup` once while online. Setup needs the project's CUDA-enabled `.venv-ml` and downloads approximately 15.2 GB. Once it completes, the normal launch runs offline. Enable the NVIDIA GPU if the laptop is in a power mode that makes it unavailable.

Start the site before presenting and send a short warm-up question before opening a fresh chat. A comparison can reuse a prior complete result when the question, ordered approved facts, conversation history, token budget and device layout match. Verity labels each reused result. The cache holds at most 64 results in the current process. A new question or changed input still calls ReasonKE++.

## Walk through a correction

1. In **Knowledge**, click **Approve fictional India handbook**. This installs nine approved facts at revision 9.
2. In a fresh **Chat**, ask **In which Indian city is the office of the on-call contact for the team that owns Kaveri Payment Gateway in release 2?** The original answer is **Chennai**.
3. In **Knowledge**, click **Draft the example ownership update**, review the source and scope, then click **Approve & replace version**. Revision 10 holds the ownership correction to **Pune Reliability Team**.
4. In a new chat, ask the **exact same three-hop question**. The new owner leads to **Arjun Deshmukh**, whose office is in **Hyderabad**. Expand answer evidence to show the supplied facts.
5. On that answer, open **Compare original & corrected**. Confirm **Approved memory at a revision** and reference revision **9**, then click **Run comparison**. Both sides can reuse the replies from steps 2 and 4, showing **Chennai** and **Hyderabad** with provenance labels.
6. In **Knowledge**, on the active ownership correction, click **Roll back to previous version**. Revision 11 restores the initial owner. Ask the three-hop question again in a new chat to show **Chennai**. The approval and rollback history remains visible.

For an unaffected question, ask which team owns the gateway in **release 1**. It remains **Chennai Legacy Team**. For ordinary conversation, ask **Explain overfitting in two short sentences.**

The fictional entities and corrections are demonstration inputs. Generated answers and retrieved facts remain inspectable in the site.

## Rehearsal check

On December 2, 2026, both laptop configurations matched all 14 expected answers on the fictional Kaveri handbook and passed all 12 consistency checks. In the accelerated run, nine responses were freshly generated and five reused an exact completion. The matched nine fresh questions had a median website time of 38.3 seconds with the CPU output projection and 17.1 seconds with the GPU output projection. The three-hop answers took 24.6 and 25.1 seconds when first requested in the accelerated run.

The first run's historical comparison generated both sides and took 131.4 seconds. The accelerated run's comparison reused the two previously generated answers and took 0.13 seconds at the local API. The timings come from separate rehearsals of this workflow. A comparison can still take two generations when neither request is cached.

To rerun the rehearsal, launch with a fresh workspace and run the following in a second PowerShell window. The check adds facts and chats to its workspace, so use a separate launch for the panel. Inspect the receipt's outcome counts, consistency checks and per-answer `cache_hit` fields. Start the launcher with `-NoCache` to measure only fresh generations. The rehearsal uses a single fictional handbook and is separate from the held-out benchmark.

```powershell
.\.venv-chat\Scripts\python.exe -m scripts.verify_india_http --base-url http://127.0.0.1:8016 --output "$env:LOCALAPPDATA\Verity\reasonke-rehearsal.json"
```
