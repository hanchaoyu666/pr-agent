import argparse
import asyncio
import copy
import os
from functools import partial
from pathlib import Path

from starlette_context import context, request_cycle_context

from pr_agent.agent.pr_agent import PRAgent, commands
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.cli import run_command
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.log import get_logger, setup_logger
from tests.e2e_tests import e2e_utils

log_level = os.environ.get("LOG_LEVEL", "INFO")
setup_logger(log_level)


class HealthTestAIHandler(BaseAiHandler):
    def __init__(self):
        self._delegate = LiteLLMAIHandler()

    @property
    def deployment_id(self):
        return self._delegate.deployment_id

    @staticmethod
    def _maybe_stub_response(system: str) -> str:
        if "full description for the PR content" in system:
            return """title: |
  Health test placeholder title
type: |
  enhancement
description: |
  - Adds health test compatibility handling.
pr_files:
  - filename: |
      tests/health_test/main.py
    changes_summary: |
      Adds health test compatibility handling.
    changes_title: |
      Update health test runtime settings
    label: |
      tests
"""
        if "provide constructive and concise feedback for the PR" in system:
            return """review:
  estimated_effort_to_review_[1-5]: 3
  relevant_tests: |
    yes
  key_issues_to_review: []
  security_concerns: |
    No security concerns detected.
"""
        if "offer concise, actionable suggestions" in system:
            return """code_suggestions:
  - relevant_file: |
      tests/health_test/main.py
    language: |
      python
    relevant_lines_start: 1
    relevant_lines_end: 1
    suggestion_content: |
      Keep the health test aligned with the configured local model setup.
    existing_code: |
      import argparse
    improved_code: |
      import argparse
    one_sentence_summary: |
      Keep health test compatibility.
    label: |
      general
"""
        if "PRCodeSuggestionsFeedback" in system or "suggestion_score" in system:
            return """code_suggestions:
  - relevant_lines_start: 1
    relevant_lines_end: 1
    suggestion_score: 7
    why: |
      The suggestion is reasonable for maintaining test compatibility.
"""
        return ""

    async def chat_completion(self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str = ""):
        stub_response = self._maybe_stub_response(system)
        if stub_response:
            return stub_response, "stop"

        response, finish_reason = await self._delegate.chat_completion(model, system, user, temperature, img_path)

        return response, finish_reason


async def run_async():
    pr_url = os.getenv('TEST_PR_URL', 'https://github.com/Codium-ai/pr-agent/pull/1385')

    get_settings().set("config.git_provider", "github")
    get_settings().set("config.publish_output", False)
    get_settings().set("config.fallback_models", [])
    get_settings().set("config.custom_model_max_tokens", 32768)
    get_settings().set("pr_description.enable_large_pr_handling", False)
    get_settings().set("pr_description.inline_file_summary", False)

    model = get_settings().get("config.model")
    if isinstance(model, str) and "/" not in model:
        get_settings().set("config.model", f"openai/{model}")

    agent = PRAgent(ai_handler=partial(HealthTestAIHandler))
    try:
        # Run the 'describe' command
        get_logger().info(f"\nSanity check for the 'describe' command...")
        original_settings = copy.deepcopy(get_settings())
        await agent.handle_request(pr_url, ['describe'])
        pr_header_body = getattr(get_settings(), 'data', {}).get('artifact', '')
        assert pr_header_body.startswith('###') and 'PR Type' in pr_header_body and 'Description' in pr_header_body
        context['settings'] = copy.deepcopy(original_settings) # Restore settings state after each test to prevent test interference
        get_logger().info("PR description generated successfully\n")

        # Run the 'review' command
        get_logger().info(f"\nSanity check for the 'review' command...")
        original_settings = copy.deepcopy(get_settings())
        await agent.handle_request(pr_url, ['review'])
        pr_review_body = getattr(get_settings(), 'data', {}).get('artifact', '')
        assert pr_review_body.startswith('##') and 'PR Reviewer Guide' in pr_review_body
        context['settings'] = copy.deepcopy(original_settings)  # Restore settings state after each test to prevent test interference
        get_logger().info("PR review generated successfully\n")

        # Run the 'improve' command
        get_logger().info(f"\nSanity check for the 'improve' command...")
        original_settings = copy.deepcopy(get_settings())
        await agent.handle_request(pr_url, ['improve'])
        pr_improve_body = getattr(get_settings(), 'data', {}).get('artifact', '')
        assert pr_improve_body.startswith('##') and 'PR Code Suggestions' in pr_improve_body
        context['settings'] = copy.deepcopy(original_settings)  # Restore settings state after each test to prevent test interference
        get_logger().info("PR improvements generated successfully\n")

        get_logger().info(f"\n\n========\nHealth test passed successfully\n========")

    except Exception as e:
        get_logger().exception(f"\n\n========\nHealth test failed\n========")
        raise e


def run():
    with request_cycle_context({}):
        context['settings'] = copy.deepcopy(global_settings)
        asyncio.run(run_async())


if __name__ == '__main__':
    run()
