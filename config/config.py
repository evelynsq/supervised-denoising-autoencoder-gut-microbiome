from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import DirectoryPath, FilePath
from pathlib import Path

# get the absolute path where .env is
env_path = Path(__file__).resolve().parent/'.env'

# type-enforce the runtime variables used
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=env_path, env_file_encoding='utf-8')

    batch_size: int = 32
    seed: int = 0

settings = Settings()