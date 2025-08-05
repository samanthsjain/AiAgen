from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv


load_dotenv()

@tool
def add_tool(a:float, b:float)->str:
    """A tool that is beneficial when it comes to performing addition with numbers"""
    print("Addition Tool Invoked!")
    return f'The sum of {a} and {b} is {a+b}'

@tool
def subtract(a:float, b:float)->str:
    """Useful tool when it comes to subtracting two numbers"""
    print("Subtraction Tool Invoked!")
    return f"The difference is {a-b}"




def main():
    llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")
    tools = [add_tool,subtract]
    agent_exec = create_react_agent(llm, tools)

    print("Welcome, I am your AI assistant. Type 'quit' to exit.")
    print("You can either chat with me or request me to perform calculations.")


    while True:
        user_in = input("\nYou: ").strip()
        if user_in.lower() == 'quit':
            break
        print("\nChatbot: ", end = '')
        for chunk in agent_exec.stream(
            {"messages":[HumanMessage(content=user_in)]}
        ):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk['agent']['messages']:
                    print(message.content, end = "")
        print()


if __name__ == "__main__":
    main()