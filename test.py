import os
import asyncio
import threading
import queue
import collections
import time
import json
import io
import math
import wave

import pyttsx3
import webrtcvad
import sounddevice as sd
import numpy as np
import requests
from anthropic import Anthropic, APITimeoutError, APIConnectionError, APIStatusError
from dotenv import load_dotenv
from browser_use import Agent, Browser
from langchain_google_genai import ChatGoogleGenerativeAI
import google.generativeai as genai
from browser_use import ChatAnthropic

load_dotenv()

LLM_API_KEY   = os.getenv("LLM_API_KEY")
LLM_BASE_URL  = "https://ai-gateway.andrew.cmu.edu"
MODEL         = "gpt-5.4-pro"
BROWSER_MODEL    = "gemini-2.5-flash"

async def test_rag():
    browser=Browser()
    task="""
     1. https://irembo.gov.rw/home/citizen/all_services
     2. change language to english
     3. login with existing acount using phone number 0780465060 and password Nileo*01
     4. click on birth services and apply for a birth certificate for myself 
     5. the processing district is Gasabo and the processing sector is Jali and the reason is education
     6. proceed with submitting and then paying. 
     """
     
     
    agent=Agent(task= task, llm=ChatAnthropic(model=BROWSER_MODEL, base_url=LLM_BASE_URL, api_key=os.getenv("LLM_API_KEY")), browser=browser)
    await agent.run()
if __name__ == "__main__":
    asyncio.run(test_rag())