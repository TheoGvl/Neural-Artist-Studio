import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.models import vgg19, VGG19_Weights
from PIL import Image
import flet as ft

# --- Configuration & Setup ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMSIZE = 256  

loader = transforms.Compose([
    transforms.Resize((IMSIZE, IMSIZE)),
    transforms.ToTensor()
])
unloader = transforms.ToPILImage()

def image_loader(image_name):
    if not os.path.exists(image_name):
        # Create a blank image if the file is missing
        img = Image.new('RGB', (IMSIZE, IMSIZE), color = 'gray')
        img.save(image_name)
    image = Image.open(image_name).convert('RGB')
    image = loader(image).unsqueeze(0)  # type: ignore
    return image.to(DEVICE, torch.float)

# --- The Neural Math ---
def gram_matrix(input_tensor):
    a, b, c, d = input_tensor.size()
    features = input_tensor.view(a * b, c * d)
    G = torch.mm(features, features.t())
    return G.div(a * b * c * d)

class ContentLoss(nn.Module):
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()
    def forward(self, input):
        self.loss = nn.functional.mse_loss(input, self.target)
        return input

class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super(StyleLoss, self).__init__()
        self.target = gram_matrix(target_feature).detach()
    def forward(self, input):
        G = gram_matrix(input)
        self.loss = nn.functional.mse_loss(G, self.target)
        return input

# --- Loading the VGG-19 Brain ---
class StyleTransferEngine:
    def __init__(self):
        print("Loading VGG19 Vision Model...")
        self.cnn = vgg19(weights=VGG19_Weights.DEFAULT).features.to(DEVICE).eval()
        self.normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE)
        self.normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE)

    def run_style_transfer(self, content_img, style_img, input_img, style_weight=1000000, content_weight=1, num_steps=50, update_ui=None):
        print(f"Painting with Style: {style_weight} | Content: {content_weight}")
        
        content_layers = ['conv_4']
        style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        
        content_losses = []
        style_losses = []
        
        model = nn.Sequential()
        # Add normalization layer to the model
        class Normalization(nn.Module):
            def __init__(self, mean, std):
                super(Normalization, self).__init__()
                self.mean = torch.tensor(mean).view(-1, 1, 1)
                self.std = torch.tensor(std).view(-1, 1, 1)
            def forward(self, img):
                return (img - self.mean) / self.std
                
        model.add_module("normalization", Normalization(self.normalization_mean, self.normalization_std))
        
        i = 0
        for layer in self.cnn.children():
            if isinstance(layer, nn.Conv2d): i += 1; name = f'conv_{i}'
            elif isinstance(layer, nn.ReLU): name = f'relu_{i}'; layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d): name = f'pool_{i}'
            elif isinstance(layer, nn.BatchNorm2d): name = f'bn_{i}'
            else: raise RuntimeError(f'Unrecognized layer: {layer.__class__.__name__}')

            model.add_module(name, layer)

            if name in content_layers:
                target = model(content_img).detach()
                content_loss = ContentLoss(target)
                model.add_module(f"content_loss_{i}", content_loss)
                content_losses.append(content_loss)

            if name in style_layers:
                target_feature = model(style_img).detach()
                style_loss = StyleLoss(target_feature)
                model.add_module(f"style_loss_{i}", style_loss)
                style_losses.append(style_loss)

        for i in range(len(model) - 1, -1, -1):
            if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
                break
        model = model[:(i + 1)]

        optimizer = optim.LBFGS([input_img.requires_grad_()])
        run = [0]

        while run[0] <= num_steps:
            def closure():
                with torch.no_grad():
                    input_img.clamp_(0, 1)

                optimizer.zero_grad()
                model(input_img)
                
                style_score = torch.tensor(0.0, device=DEVICE, requires_grad=True).clone()
                content_score = torch.tensor(0.0, device=DEVICE, requires_grad=True).clone()

                for sl in style_losses: style_score = style_score + sl.loss
                for cl in content_losses: content_score = content_score + cl.loss

                style_score = style_score * style_weight
                content_score = content_score * content_weight

                loss = style_score + content_score
                loss.backward()

                run[0] += 1
                if update_ui and run[0] % 5 == 0:
                    update_ui(run[0], num_steps)
                        
                return style_score + content_score

            optimizer.step(closure)

        with torch.no_grad():
            input_img.clamp_(0, 1)

        return input_img

# --- Flet Graphical Interface ---
def main(page: ft.Page):
    page.title = "Neural Artist Studio"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = "#0f172a"  
    page.padding = ft.padding.all(40)
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    page.scroll = ft.ScrollMode.AUTO

    engine = StyleTransferEngine()
    
    header = ft.Container(
        content=ft.Column([
            ft.Text("Neural Style Studio", size=38, weight=ft.FontWeight.W_900, color="#38bdf8"),
            ft.Text("Transform photos into art using PyTorch & VGG-19", size=16, color="#94a3b8")
        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
        margin=ft.margin.only(bottom=30)
    )
    
    # Dynamic text for slider values
    style_val_text = ft.Text("1,000,000", weight=ft.FontWeight.W_900, color="#e879f9", size=16)
    content_val_text = ft.Text("1", weight=ft.FontWeight.W_900, color="#38bdf8", size=16)

    def on_style_change(e):
        # Format the number with commas for better readability
        style_val_text.value = f"{int(e.control.value):,}" 
        page.update()

    def on_content_change(e):
        content_val_text.value = f"{int(e.control.value)}"
        page.update()

    style_slider = ft.Slider(min=100000, max=2000000, value=1000000, divisions=19, active_color="#e879f9", inactive_color="#334155", on_change=on_style_change)
    content_slider = ft.Slider(min=1, max=100, value=1, divisions=99, active_color="#38bdf8", inactive_color="#334155", on_change=on_content_change)

    control_card = ft.Card(
        elevation=15,
        width=500,
        content=ft.Container(
            bgcolor="#1e293b", 
            padding=ft.padding.all(30),
            content=ft.Column([
                # Style Controls Row
                ft.Row([
                    ft.Icon(ft.Icons.PALETTE, color="#e879f9"), 
                    ft.Text("Style Strength (Painting):", weight=ft.FontWeight.BOLD, color="#f8fafc", size=16),
                    style_val_text 
                ]),
                style_slider,
                ft.Container(height=15),
                
                # Content Controls Row
                ft.Row([
                    ft.Icon(ft.Icons.CAMERA_ALT, color="#38bdf8"), 
                    ft.Text("Content Strength (Photo):", weight=ft.FontWeight.BOLD, color="#f8fafc", size=16),
                    content_val_text 
                ]),
                content_slider
            ])
        )
    )

    progress_bar = ft.ProgressBar(width=500, value=0, visible=False, color="#38bdf8", bgcolor="#334155")
    status_text = ft.Text("Ready. Ensure 'content.jpg' and 'style.jpg' are in your folder.", color="#94a3b8", italic=True)
    
    result_image = ft.Image(src="", width=256, height=256, fit=ft.BoxFit.CONTAIN)
    
    image_canvas = ft.Container(
        content=result_image,
        border_radius=12,
        border=ft.border.all(3, "#334155"),
        padding=10,
        bgcolor="#020617", 
        visible=False,
        shadow=ft.BoxShadow(spread_radius=1, blur_radius=15, color="#80000000")
    )
    # --- Painting Logic ---
    def paint_image(e):
        btn_paint.disabled = True
        progress_bar.visible = True
        progress_bar.value = 0
        image_canvas.visible = False
        status_text.value = "Initializing AI Brain..."
        status_text.color = "#e879f9"
        page.update()

        content_tensor = image_loader("content.jpg")
        style_tensor = image_loader("style.jpg")
        input_tensor = content_tensor.clone()

        def update_progress(current, total):
            progress_bar.value = current / total
            status_text.value = f"Painting... Step {current}/{total}"
            page.update()

        output_tensor = engine.run_style_transfer(
            content_tensor, 
            style_tensor, 
            input_tensor, 
            style_weight=int(style_slider.value or 1000000), 
            content_weight=int(content_slider.value or 1),
            num_steps=50, 
            update_ui=update_progress
        )

        # Create a unique filename each time to prevent UI caching issues
        unique_filename = f"art_{int(time.time())}.jpg"
        
        final_img = unloader(output_tensor.cpu().squeeze(0))
        final_img.save(unique_filename)
        
        # Load the newly generated image using its absolute file path
        result_image.src = os.path.abspath(unique_filename)
        
        image_canvas.visible = True
        progress_bar.visible = False
        btn_paint.disabled = False
        status_text.value = f"✅ Masterpiece Complete! (Saved as {unique_filename})"
        status_text.color = "#4ade80" 
        page.update()

    btn_paint = ft.ElevatedButton(
        content=ft.Row([
            ft.Icon(ft.Icons.AUTO_AWESOME, color="#ffffff"), 
            ft.Text("Generate Masterpiece", size=18, weight=ft.FontWeight.W_800, color="#ffffff")
        ], tight=True),
        style=ft.ButtonStyle(
            bgcolor="#0ea5e9", 
            padding=ft.padding.symmetric(horizontal=30, vertical=20),
            shape=ft.RoundedRectangleBorder(radius=12),
        ),
        on_click=paint_image
    )
    # --- Add UI Elements to Page ---
    page.add(
        header,
        control_card,
        ft.Container(height=20),
        btn_paint,
        ft.Container(height=15),
        progress_bar,
        status_text,
        ft.Container(height=20),
        image_canvas
    )

ft.run(main)