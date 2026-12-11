import warnings
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*", category=UserWarning)
from dotenv import load_dotenv

load_dotenv()

from dataclasses import dataclass

@dataclass
class EmailContext:
    email_address : str = "abc@gmail.com",
    password: str = "abc1233"

from langchain.agents import AgentState

class AuthenticatedState(AgentState):
    authenticated: bool

from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from langchain.messages import ToolMessage

@tool
def check_inbox():
    """
    Check the inbox for the recent emails
    """
    return """
    Hi SHIV,
    I'm going to be in gwalior next week and wondering if we could grab a coffe?
    """

@tool
def send_email(to: str, subject: str, body: str):
    """Send an response email"""
    return f"Email send to {to} with subject {subject} and body {body}"

@tool
def authenticate(email: str, password : str, runtime: ToolRuntime) -> Command:
    """Authenticate the user with the given email and password"""
    if email == runtime.context.email_address and password == runtime.context.password:
        return Command(update = {
            "authenticated": True,
            "messages": [ToolMessage(
                "Sucessfully authenticated",
                tool_call_id = runtime.tool_call_id
            )]
        })
    else:
        return Command(update = {
            "authenticated": False,
            "messages": [ToolMessage(
                "Authentication failed",
                tool_call_id = runtime.tool_call_id
            )]
        })

from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from typing import Callable

@wrap_model_call
def dynamic_tool_call(request: ModelRequest, 
handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:

    """Allow read inbox and send email tools only if user provides correct email and password"""

    authenticated = request.state.get("authenticated")
    
    if authenticated:
        tools = [check_inbox, send_email]
    else:
        tools = [authenticate]

    request = request.override(tools=tools) 
    return handler(request)



from langchain.agents.middleware import dynamic_prompt

authenticated_prompt = """You are a helpful assistant that can check the inbox and send emails. 
Your first step after authentication is to check the inbox."""
unauthenticated_prompt = "You are a helpful assistant that can authenticate users."

@dynamic_prompt
def dynamic_prompt(request: ModelRequest) -> str:
    """Generate system prompt based on authentication status"""
    authenticated = request.state.get("authenticated")

    if authenticated:
        return authenticated_prompt
    else:
        return unauthenticated_prompt
    

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import HumanInTheLoopMiddleware

agent = create_agent(
    "groq:openai/gpt-oss-120b",
    tools=[authenticate, check_inbox, send_email],
    checkpointer=InMemorySaver(),
    state_schema=AuthenticatedState,
    context_schema=EmailContext,
    middleware=[
        dynamic_tool_call, 
        dynamic_prompt,
        HumanInTheLoopMiddleware(
            interrupt_on={
                "authenticate": False,
                "check_inbox": False,
                "send_email": True,
            })
        ]
    )

from langchain.messages import HumanMessage

config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [HumanMessage(content="abc@gmail.com, abc123")]},
    context=EmailContext(),
    config=config
)

print(response['messages'][-1].content)