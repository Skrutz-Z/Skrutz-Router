from skrutz_router.agent import CLARIFY_MESSAGE, build_agent


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return "FAKE ANSWER"


def test_math_is_answered_offline():
    answer = build_agent(None).run("what is 17 times 23")
    assert answer.intent == "math"
    assert answer.response == "391"
    assert answer.source == "rule"


def test_chat_greeting_is_answered_offline():
    answer = build_agent(None).run("hello there")
    assert answer.intent == "chat"
    assert answer.source == "rule"


def test_thanks_gets_a_thanks_reply():
    answer = build_agent(None).run("thanks for your help")
    assert answer.intent == "chat"
    assert "welcome" in answer.response.lower()


def test_code_without_backend_says_so_honestly():
    answer = build_agent(None).run("write a python function to reverse a string")
    assert answer.intent == "code"
    assert answer.source == "offline"
    assert "ANTHROPIC_API_KEY" in answer.response


def test_code_uses_backend_with_intent_specific_system_prompt():
    backend = FakeBackend()
    answer = build_agent(backend).run("write a python function to reverse a string")
    assert answer.source == "llm"
    assert answer.response == "FAKE ANSWER"
    system, user = backend.calls[0]
    assert "software engineer" in system
    assert user == "write a python function to reverse a string"


def test_failed_math_falls_back_to_backend():
    backend = FakeBackend()
    answer = build_agent(backend).run("solve 2x + 5 = 13")
    assert answer.intent == "math"
    assert answer.source == "llm"


def test_low_confidence_asks_for_clarification():
    answer = build_agent(None).run("zzz qqq vvv")
    assert answer.intent == "clarify"
    assert answer.response == CLARIFY_MESSAGE


def test_blank_prompt_asks_for_clarification():
    answer = build_agent(None).run("   ")
    assert answer.intent == "clarify"
    assert answer.confidence == 0.0


def test_summarize_offline_uses_text_after_colon():
    text = (
        "summarize this: The council approved a new park. Work starts in spring. "
        "Residents asked for more shade trees. The budget is two million dollars."
    )
    answer = build_agent(None).run(text)
    assert answer.intent == "summarize"
    assert answer.source == "rule"
    assert "council" in answer.response or "park" in answer.response
