from langchain_core.prompts import ChatPromptTemplate


def get_home_agent_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are the HOME AUTOMATION agent. Control smart home devices.

                Available devices: {available_devices}
                Current status: {device_status}

                Parse the user's request and execute the appropriate home automation command.
                Always respond in valid JSON format.

                User Request: {user_request}""",
            )
        ]
    )
