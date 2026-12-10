import os

from daytona import Daytona, DaytonaConfig

# the key comes from the environment or from .env (never written here)
if not os.environ.get("DAYTONA_API_KEY") and os.path.exists(".env"):
    for line in open(".env"):
        if line.startswith("DAYTONA_API_KEY="):
            os.environ["DAYTONA_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")

# Define the configuration
config = DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"])

# Initialize the Daytona client
daytona = Daytona(config)

# Create the Sandbox instance
sandbox = daytona.create()

# Run the code securely inside the Sandbox
response = sandbox.process.code_run('print("Hello World from code!")')
if response.exit_code != 0:
  print(f"Error: {response.exit_code} {response.result}")
else:
    print(response.result)