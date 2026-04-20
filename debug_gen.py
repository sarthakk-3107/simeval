"""Quick debug: generate just 3 samples and print everything."""
import json
from simeval.generate import _build_tool_list, _generate_one, SYSTEM_PROMPT
from simeval.utils import load_config, load_env, load_tool_schema
from openai import OpenAI

config = load_config()
schema = load_tool_schema()
client = OpenAI(api_key=load_env())
tool_list = _build_tool_list(schema)
system_prompt = SYSTEM_PROMPT.format(tool_list=tool_list)
valid_tools = {t["name"] for t in schema["tools"]}

print("Valid tools:", valid_tools)
print("-" * 60)

for i in range(3):
    result = _generate_one(
        client=client,
        model=config["generation"]["model"],
        system_prompt=system_prompt,
        domain="receipt",
        complexity="simple",
        scenario_desc="User photographs a receipt from a restaurant",
        typical_tools=["extract_receipt", "split_bill"],
        temperature=0.9,
    )
    print(f"\nSample {i+1}:")
    print(json.dumps(result, indent=2) if result else "FAILED")