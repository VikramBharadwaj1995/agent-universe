import json
import re
from typing import Optional
from env.tools import call_tool

MAX_TURNS = 8

class AgentEnv:
    """
    Gym-style agentic environment.

    An episode:
    1. Reset with a task -> returns initial prompt (list of messages)
    2. Step with model's text output -> executes tool if called, returns observation
    3. Episode ends when model outputs <answer>...</answer> or max turns exceeded
    """

    def __init__(self, system_prompt: str, max_turns: int = MAX_TURNS):
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.messages = []
        self.turn = 0
        self.done = False
        self.final_answer = None

    def reset(self, task: str) -> list[dict]:
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        self.turn = 0
        self.done = False
        self.final_answer = None
        return self.messages.copy()

    def step(self, model_output: str) -> tuple[list[dict], bool, dict]:
        info = {"tool_name": None, "tool_result": None, "final_answer": None}
        self.messages.append({"role": "assistant", "content": model_output})

        answer_match = re.search(r"<answer>(.*?)</answer>", model_output, re.DOTALL)
        if answer_match:
            self.final_answer = answer_match.group(1).strip()
            info["final_answer"] = self.final_answer
            self.done = True
            return self.messages.copy(), True, info

        tool_match = re.search(r"<tool_call>(.*?)</tool_call>", model_output, re.DOTALL)
        if tool_match:
            try:
                tool_call = json.loads(tool_match.group(1).strip())
                tool_name = tool_call.get("tool", "")
                tool_args = tool_call.get("args", {})
                tool_result = call_tool(tool_name, tool_args)
                info["tool_name"] = tool_name
                info["tool_result"] = tool_result
            except json.JSONDecodeError:
                tool_result = "Error: malformed tool call JSON"
                info["tool_result"] = tool_result

            observation = f"<tool_result>\n{tool_result}\n</tool_result>"
            self.messages.append({"role": "user", "content": observation})
        else:
            self.done = True
            return self.messages.copy(), True, info

        self.turn += 1
        if self.turn >= self.max_turns:
            self.done = True

        return self.messages.copy(), self.done, info

    def get_full_trajectory(self) -> list[dict]:
        return self.messages.copy()
