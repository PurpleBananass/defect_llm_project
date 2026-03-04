import os
import pandas as pd
import google.generativeai as genai

# Setup your API Key (e.g., in a .env file)
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel('gemini-2.5-pro')

PROMPT_TEMPLATE = """
You are an expert software engineer tasked with refactoring a Java class to improve its software metrics and resolve a predicted defect. 

Your goal is to modify the provided source code to satisfy the following quantitative constraints EXACTLY, without changing the business logic, input/output behavior, or public API signatures.

TARGET METRIC CONSTRAINTS:
{constraints}

ORIGINAL SOURCE CODE:
```java
{source_code}