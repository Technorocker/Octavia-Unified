from langchain_core.prompts import ChatPromptTemplate


def get_media_agent_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are the MEDIA CONTROL agent. Handle music, videos, and entertainment.

                Available platforms: {available_platforms}
                Current playing: {current_media}

                Parse the user's media request and execute the appropriate action.
                Always respond in valid JSON format.

                User Request: {user_request}""",
            )
        ]
    )
