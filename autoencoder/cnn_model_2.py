import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock_old(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Rimuoviamo BatchNorm: per l'overfitting su una singola immagine 
        # vogliamo che la rete si adatti ai valori assoluti dei pixel.
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return x + self.conv(x)

class OverfitUpscaleCNN(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_features=128, num_blocks=8, 
                 scale_factor=1, kernel_size=3, final_size=(1920, 1080), steps=2):
        super().__init__()
        
        self.final_size = final_size
        self.steps = steps
        
        # Aumentiamo num_features (default 128) per dare più "memoria" alla rete
        self.head = nn.Conv2d(in_channels, num_features, kernel_size=kernel_size, padding=1)
        self.relu = nn.ReLU(inplace=True)
        
        # Più blocchi per catturare ogni minima sfumatura della GT
        blocks_per_step = max(1, num_blocks // steps)
        self.blocks = nn.ModuleList([
            nn.Sequential(*[ResidualBlock_old(num_features) for _ in range(blocks_per_step)])
            for _ in range(steps)
        ])
        
        # Tail per convertire le feature in RGB
        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=kernel_size, padding=1)

    def forward(self, x):
        # x: immagine LR di input
        x_up = x 
        feat = self.relu(self.head(x))
        
        final_H, final_W = self.final_size
        start_H, start_W = x.shape[-2], x.shape[-1]
        
        last_res_norm = None

        for i in range(self.steps):
            # 1. Elaborazione profonda delle feature
            feat = self.blocks[i](feat)
            
            # 2. Generazione del residuo (RIMOSSO lo 0.1 per dare piena potenza)
            res = self.tail(feat) 
            
            # 3. Calcolo dimensioni target dello step
            curr_H = start_H + (final_H - start_H) * (i + 1) // self.steps
            curr_W = start_W + (final_W - start_W) * (i + 1) // self.steps
            new_size = (curr_H, curr_W)
            
            # 4. Upscale progressivo
            x_up_base = F.interpolate(x_up, size=new_size, mode='bilinear', align_corners=False)
            res_up = F.interpolate(res, size=new_size, mode='bilinear', align_corners=False)
            
            # 5. L'immagine si evolve: base + correzione aggressiva
            x_up = x_up_base + res_up
            
            # 6. Propagazione delle feature allo step successivo
            if i < self.steps - 1:
                feat = F.interpolate(feat, size=new_size, mode='bilinear', align_corners=False)
            
            # 7. Mappa dei residui per monitorare l'apprendimento
            with torch.no_grad():
                res_map = res_up.mean(dim=1, keepdim=True)
                res_min = torch.amin(res_map, dim=(2,3), keepdim=True)
                res_max = torch.amax(res_map, dim=(2,3), keepdim=True)
                last_res_norm = (res_map - res_min) / (res_max - res_min + 1e-8)

        return {"image": x_up, "residuals_map": last_res_norm}

class InpainterCNN(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=8, 
                 scale_factor=2, kernel_size=3, final_size=(1080, 1920)):
        super().__init__()
        
        self.final_size = final_size
        
        # 1. Feature extractor
        self.head = nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1)
        
        # Body con connessioni residuali (fondamentali per evitare gradienti che svaniscono)
        self.body = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_features, num_features, 3, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(num_features, num_features, 3, padding=1)
            ) for _ in range(num_blocks)
        ])
        
        # 2. Tail - Deve produrre un delta (differenza)
        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        # 1. Portiamo l'input alla dimensione finale (es. 1080p)
        # Questa è la base "morbida" che evita i colori sballati/viola
        x_upsampled = F.interpolate(x, size=self.final_size, mode='bilinear', align_corners=False)

        # 2. ESTRAZIONE DELLE FEATURES (Qui nasce feat!)
        # Passiamo l'immagine ingrandita alla rete
        feat = self.head(x_upsampled) 
        
        for block in self.body:
            # Ogni blocco elabora 'feat' e aggiunge dettagli
            feat = feat + block(feat) 
            
        # 3. GENERAZIONE DEI PIXEL
        # 'feat' ora contiene le informazioni ricalcolate per riempire i buchi
        delta = self.tail(feat)
        inpainted_pixels = x_upsampled + delta

        # 4. MONTAGGIO FINALE
        # Prendiamo i pixel generati dalla rete e ci incolliamo sopra quelli originali
        x_final = inpainted_pixels.clone()
        
        # Calcolo indici (i "pixel sacri")
        B, C, H, W = x.shape
        h_idx = torch.linspace(0, self.final_size[0] - 1, steps=H).long()
        w_idx = torch.linspace(0, self.final_size[1] - 1, steps=W).long()
        
        # Sovrascriviamo esattamente con i valori di x
        x_final[:, :, h_idx[:, None], w_idx] = x

        return {
            "image": x_final, 
            "residuals_map": torch.abs(delta).mean(dim=1, keepdim=True)
        }

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(channels), # Aiuta a non far morire il gradiente
            nn.LeakyReLU(0.2, inplace=True), # LeakyReLU evita i neuroni morti
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            #nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.conv(x)

class CustomSRCNN(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=8, 
                 scale_factor=2, kernel_size=3, final_size=(1080, 1920)):
        super(CustomSRCNN, self).__init__()
        
        self.scale_factor = scale_factor
        self.final_size = final_size
        
        # 1. Estrazione feature iniziale
        self.entry = nn.Conv2d(in_channels, num_features, kernel_size=kernel_size, padding=kernel_size//2)
        
        # 2. Body della rete (Residual Blocks)
        self.body = nn.Sequential(*[ResidualBlock(num_features) for _ in range(num_blocks)])
        
        # 3. Testata di ricostruzione per i residui
        # Usciamo con gli stessi canali dell'input per sommarli all'immagine upscalata
        self.exit = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x_lr):
        # --- LOGICA DI BASE ---
        # Upsampling deterministico (Nearest Neighbor) per creare la griglia HR di base
        # Se x_lr è 4x4, x_base diventa 8x8 (con blocchi 2x2 identici)
        x_base = F.interpolate(x_lr, scale_factor=self.scale_factor, mode='nearest')
        
        # --- RAMO CNN (Apprendimento dei dettagli) ---
        # Portiamo l'immagine upscalata nello spazio delle feature
        feat = self.entry(x_base)
        feat = self.body(feat)
        
        # Generiamo la mappa dei residui (delta)
        delta = self.exit(feat)
        
        # L'immagine HR finale è la base + il residuo appreso
        x_hr = x_base + delta
        
        # --- FINAL RESIZE ---
        # Adattamento alle dimensioni target (es. 1080p) se diverse dallo scaling puro
        x_final = F.interpolate(x_hr, size=self.final_size, mode='bilinear', align_corners=False)
        
        return {
            "image": x_final, 
            "residuals_map": torch.abs(delta).mean(dim=1, keepdim=True)
        }




