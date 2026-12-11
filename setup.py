from setuptools import find_packages,setup

setup(name="investment-research-system",
       version="0.0.1",
       author="Manan",
       author_email="manan10195@gmail.com",
       packages=find_packages(),
       install_requires=['lancedb','langchain','langgraph','tavily-python','polygon']
       )