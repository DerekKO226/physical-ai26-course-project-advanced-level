"""Continue the standard action expert and retain the Aligned360 normalizer."""
from tune_vision import fixed_processors, train

if __name__ == "__main__":
    train.make_pre_post_processors = fixed_processors
    train.main()
