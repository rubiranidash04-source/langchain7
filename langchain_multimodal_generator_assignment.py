from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize model
model = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7,
    max_tokens=300
)

# Output parser
parser = StrOutputParser()

# Prompt Templates

tweet_prompt = PromptTemplate.from_template(
    """
    Create a Twitter/X post for the product: {product}
    Rules:
    - Maximum 280 characters
    - Include hashtags
    - Make it engaging
    """
)

linkedin_prompt = PromptTemplate.from_template(
    """
    Create a professional LinkedIn post for the product: {product}
    Rules:
    - Professional tone
    - Use bullet points
    - Highlight key benefits
    """
)

instagram_prompt = PromptTemplate.from_template(
    """
    Create a fun and enthusiastic Instagram caption for the product: {product}
    Rules:
    - Friendly and exciting tone
    - Include emojis and hashtags
    """
)

# Create chains

tweet_chain = tweet_prompt | model | parser
linkedin_chain = linkedin_prompt | model | parser
instagram_chain = instagram_prompt | model | parser

# User Input
product_name = input("Enter Product Name: ")

# Generate Content

tweet = tweet_chain.invoke({"product": product_name})
linkedin = linkedin_chain.invoke({"product": product_name})
instagram = instagram_chain.invoke({"product": product_name})

# Print Results

print("\n================ TWEET ================\n")
print(tweet)

print("\n============= LINKEDIN POST =============\n")
print(linkedin)

print("\n=========== INSTAGRAM CAPTION ===========\n")
print(instagram)
