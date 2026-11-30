def get_run_name(data_name, model_variant, model_size, lora):
    return f"{data_name}-{model_variant}-{model_size}-lora={lora}"
