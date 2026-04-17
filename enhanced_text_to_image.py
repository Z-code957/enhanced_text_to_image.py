from huggingface_hub import InferenceClient
from PIL import ImageEnhance, ImageFilter
from datetime import datetime
from config4 import HF_API_KEY

client = InferenceClient(api_key=HF_API_KEY)

def generate_image(prompt):
    # ✅ Use a supported provider-backed model
    return client.text_to_image(
        prompt=prompt,
        model="stabilityai/stable-diffusion-xl-base-1.0"
    )

def post_process_image(image):
    image = ImageEnhance.Brightness(image).enhance(1.2)
    image = ImageEnhance.Contrast(image).enhance(1.3)
    return image.filter(ImageFilter.GaussianBlur(radius=1))

def main():
    print("AI Image Generator (Fixed Version)")
    print("Type 'quit' to exit\n")

    while True:
        prompt = input("Enter your prompt: ").strip()

        if prompt.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        try:
            print("Generating image...")
            image = generate_image(prompt)

            print("Enhancing image...")
            image = post_process_image(image)

            image.show()

            save = input("Save image? (y/n): ").lower()
            if save in ["y", "yes"]:
                filename = f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                image.save(filename)
                print(f"Saved as {filename}")

        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()