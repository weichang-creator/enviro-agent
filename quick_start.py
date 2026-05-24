#!/usr/bin/env python3
"""Quick-start verification script for Enviro-Agent.
Run this on a fresh install to verify everything works before using the agent.

Usage: python quick_start.py
"""

import sys
from pathlib import Path

PASS = "  PASS"
FAIL = "  FAIL"
WARN = "  WARN"

def check(msg, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
    return ok

def warn(msg, ok):
    print(f"[{'WARN' if not ok else 'PASS'}] {msg}")
    return True  # warnings don't fail

all_ok = True

# ============================================================
# 1. Python version
# ============================================================
print("\n=== 1. Python Environment ===")
py_ver = sys.version_info
all_ok &= check(f"Python >= 3.11 (found {py_ver.major}.{py_ver.minor}.{py_ver.micro})",
                py_ver >= (3, 11))

# ============================================================
# 2. Core packages
# ============================================================
print("\n=== 2. Core Dependencies ===")

required = {
    "openai": "LLM API client",
    "pydantic": "Data validation",
    "pydantic_settings": "Configuration management",
    "dotenv": "Environment variable loading",
    "langgraph": "Agent orchestration",
    "gradio": "Web UI",
    "numpy": "Numerical computing",
}

for mod, desc in required.items():
    try:
        __import__(mod)
        all_ok &= check(f"{desc} ({mod})", True)
    except ImportError:
        all_ok &= check(f"{desc} ({mod}) — MISSING", False)

# ============================================================
# 3. Scientific packages (optional but recommended)
# ============================================================
print("\n=== 3. Scientific Dependencies ===")

scientific = {
    "sklearn": "scikit-learn (ML models)",
    "shap": "SHAP (model interpretability)",
    "mapie": "MAPIE (conformal prediction)",
    "networkx": "NetworkX (knowledge graph)",
}

for mod, desc in scientific.items():
    try:
        __import__(mod)
        check(f"{desc} ({mod})", True)
    except ImportError:
        warn(f"{desc} ({mod}) — optional, install with: pip install {mod}", False)

# ============================================================
# 4. RDKit (special handling — compiled extension)
# ============================================================
print("\n=== 4. Cheminformatics ===")
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles("CCO")
    mw = Descriptors.MolWt(mol)
    check(f"RDKit (molecular descriptors) — MW(CCO) = {mw:.1f}", abs(mw - 46.07) < 0.1)
except ImportError:
    warn("RDKit — optional for QSAR features, install with: pip install rdkit", False)
except Exception as e:
    warn(f"RDKit — installed but error: {e}", False)

# ============================================================
# 5. MCP protocol
# ============================================================
print("\n=== 5. MCP Protocol ===")
try:
    from mcp.client.session import ClientSession
    check("MCP SDK (external tool gateway)", True)
except ImportError:
    warn("MCP SDK — optional, install with: pip install mcp", False)

# ============================================================
# 6. Model and data files
# ============================================================
print("\n=== 6. Model & Data Files ===")
builtin = Path(__file__).parent / "src" / "enviro_agent" / "tools" / "builtin"

files_to_check = [
    (builtin / "pfas_model.pkl", "PFAS QSAR trained model (408 KB)"),
    (builtin / "pfas_dataset.json", "PFAS dataset (307 compounds)"),
    (builtin / "pfas_kg_cache.json", "PFAS knowledge graph cache"),
]
for fp, desc in files_to_check:
    if fp.exists():
        size_kb = fp.stat().st_size / 1024
        check(f"{desc} — {size_kb:.0f} KB", True)
    else:
        warn(f"{desc} — not found (QSAR features will be limited)", False)

# ============================================================
# 7. Template files
# ============================================================
print("\n=== 7. HTML Templates ===")
tpl_dir = builtin / "templates" / "pages"
if tpl_dir.is_dir():
    templates = sorted(tpl_dir.glob("*.html"))
    check(f"Template directory — {len(templates)} templates found", len(templates) >= 10)
else:
    all_ok &= check("Template directory — MISSING", False)

# ============================================================
# 8. Configuration
# ============================================================
print("\n=== 8. Configuration ===")
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY", "")
if api_key and api_key != "sk-your-key-here":
    masked = api_key[:5] + "..." + api_key[-4:]
    check(f"DeepSeek API key configured ({masked})", True)
else:
    warn("DeepSeek API key not set — copy .env.example to .env and add your key", False)

# ============================================================
# 9. Quick prediction test (if RDKit available)
# ============================================================
print("\n=== 9. Quick QSAR Test ===")
try:
    from enviro_agent.tools.builtin.pfas_qsar import PFASQSARTool
    tool = PFASQSARTool()
    import asyncio
    async def test_predict():
        result = await tool.execute(
            action="predict",
            smiles="OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
        )
        return result
    result = asyncio.run(test_predict())
    import json
    ok = result.success and result.content
    if ok:
        try:
            data = json.loads(result.content)
            pred = data.get("prediction", data)
            check(f"PFOA toxicity prediction — log_lc50 = {pred}", True)
        except json.JSONDecodeError:
            check(f"PFOA toxicity prediction — {result.content[:80]}", True)
    else:
        warn(f"Prediction failed: {result.error}", False)
except ImportError as e:
    warn(f"Cannot test QSAR — {e}. Install RDKit: pip install rdkit", False)
except Exception as e:
    warn(f"QSAR test failed — {e}", False)

# ============================================================
# 10. Summary
# ============================================================
print("\n" + "=" * 60)
if all_ok:
    print("ALL CRITICAL CHECKS PASSED — Enviro-Agent is ready to use.")
    print("\nLaunch with:  python -m enviro_agent.main ui")
else:
    print("SOME CRITICAL CHECKS FAILED — review failures above.")
    print("Missing packages? Run: pip install -e \".[full]\"")
print("=" * 60)
sys.exit(0 if all_ok else 1)
