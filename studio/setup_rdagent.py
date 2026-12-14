"""Install and verify the optional factor-mining plugin without modifying Studio's environment."""

from .plugins.rdagent.runtime import VERSION, install

if __name__ == "__main__":
    install()
    print(f"RD-Agent {VERSION} 已就绪")
