import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from pythermalcomfort.models import utci
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# Define directories and files (note the trailing space in the workspace name)
work_dir = "/Users/pranjalpatel/Desktop/UTCI /"
data_dir = os.path.join(work_dir, "Data")
output_dir = os.path.join(work_dir, "Data")

lst_file = os.path.join(data_dir, "Jaipur_LST.tif")
air_temp_file = os.path.join(data_dir, "Jaipur_AirTemp.tif")
dew_point_file = os.path.join(data_dir, "Jaipur_DewPoint.tif")
wind_speed_file = os.path.join(data_dir, "Jaipur_WindSpeed.tif")

print("1. Reading reference LST (Landsat grid)...")
with rasterio.open(lst_file) as src:
    lst = src.read(1)
    lst_meta = src.meta.copy()
    lst_transform = src.transform
    lst_crs = src.crs
    lst_shape = lst.shape

print(f"   LST Shape: {lst_shape}")
print(f"   LST CRS: {lst_crs}")

# Define alignment function
def match_to_lst(input_file):
    print(f"   Resampling and aligning {os.path.basename(input_file)}...")
    with rasterio.open(input_file) as src:
        matched = np.empty(lst_shape, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=matched,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=lst_transform,
            dst_crs=lst_crs,
            resampling=Resampling.bilinear
        )
    return matched

print("2. Aligning ERA5 rasters to Landsat grid...")
air_temp = match_to_lst(air_temp_file)
dew_point = match_to_lst(dew_point_file)
wind_speed = match_to_lst(wind_speed_file)

print("3. Calculating Relative Humidity (RH) using Magnus-Tetens formula...")
# Saturation vapor pressure es (kPa)
es_ta = 0.61078 * np.exp((17.27 * air_temp) / (air_temp + 237.3))
es_td = 0.61078 * np.exp((17.27 * dew_point) / (dew_point + 237.3))
# Relative Humidity (%)
rh = (es_td / es_ta) * 100.0
rh = np.clip(rh, 0.0, 100.0)

print(f"   RH stats - Min: {np.nanmin(rh):.2f}%, Max: {np.nanmax(rh):.2f}%, Mean: {np.nanmean(rh):.2f}%")

print("4. Estimating Mean Radiant Temperature (Tmrt)...")
# Constants
sigma = 5.670374e-8  # W / (m^2 K^4)

# Convert to Kelvin
ta_k = air_temp + 273.15
lst_k = lst + 273.15

# Swinbank clear-sky atmospheric emissivity
eps_sky = 9.2e-6 * (ta_k ** 2)

# Longwave component (50% ground, 50% sky)
# Tmrt_lw^4 = 0.5 * eps_sky * Ta_K^4 + 0.5 * LST_K^4
tmrt_lw_k4 = 0.5 * eps_sky * (ta_k ** 4) + 0.5 * (lst_k ** 4)
tmrt_lw_k = tmrt_lw_k4 ** 0.25
tmrt_shade_c = tmrt_lw_k - 273.15  # Shade scenario (I_sol = 0 W/m2)

# Shortwave component (Direct Sun scenario, global solar radiation I_sol = 800 W/m^2)
I_sol = 800.0  # W/m2 (standard clear-sky value for hot May daytime)
alpha_k = 0.7   # human body absorptivity
eps_p = 0.97    # human body emissivity
# Tmrt_sun^4 = Tmrt_lw^4 + (alpha_k * I_sol) / (sigma * eps_p)
tmrt_sun_k4 = tmrt_lw_k4 + (alpha_k * I_sol) / (sigma * eps_p)
tmrt_sun_c = (tmrt_sun_k4 ** 0.25) - 273.15

print(f"   Tmrt Shade - Min: {np.nanmin(tmrt_shade_c):.2f}°C, Max: {np.nanmax(tmrt_shade_c):.2f}°C, Mean: {np.nanmean(tmrt_shade_c):.2f}°C")
print(f"   Tmrt Sun   - Min: {np.nanmin(tmrt_sun_c):.2f}°C, Max: {np.nanmax(tmrt_sun_c):.2f}°C, Mean: {np.nanmean(tmrt_sun_c):.2f}°C")

print("5. Computing UTCI values (vectorized)...")
def calculate_utci_grid(ta, tmrt, v, rh_val):
    flat_shape = ta.size
    ta_flat = ta.flatten()
    tmrt_flat = tmrt.flatten()
    v_flat = v.flatten()
    rh_flat = rh_val.flatten()
    
    utci_flat = np.full(flat_shape, np.nan, dtype=np.float32)
    valid_mask = (~np.isnan(ta_flat)) & (~np.isnan(tmrt_flat)) & (~np.isnan(v_flat)) & (~np.isnan(rh_flat))
    
    if np.any(valid_mask):
        # pythermalcomfort utci calculation
        utci_res = utci(
            tdb=ta_flat[valid_mask],
            tr=tmrt_flat[valid_mask],
            v=v_flat[valid_mask],
            rh=rh_flat[valid_mask]
        ).utci
        utci_flat[valid_mask] = utci_res
        
    return utci_flat.reshape(ta.shape)

print("   Calculating UTCI in Shade...")
utci_shade = calculate_utci_grid(air_temp, tmrt_shade_c, wind_speed, rh)
print(f"   UTCI Shade - Min: {np.nanmin(utci_shade):.2f}°C, Max: {np.nanmax(utci_shade):.2f}°C, Mean: {np.nanmean(utci_shade):.2f}°C")

print("   Calculating UTCI in Direct Sun...")
utci_sun = calculate_utci_grid(air_temp, tmrt_sun_c, wind_speed, rh)
print(f"   UTCI Sun   - Min: {np.nanmin(utci_sun):.2f}°C, Max: {np.nanmax(utci_sun):.2f}°C, Mean: {np.nanmean(utci_sun):.2f}°C")

print("6. Saving output GeoTIFF rasters...")
def save_raster(filename, data, meta):
    out_meta = meta.copy()
    out_meta.update(
        dtype=rasterio.float32,
        count=1,
        nodata=np.nan
    )
    with rasterio.open(filename, 'w', **out_meta) as dst:
        dst.write(data.astype(np.float32), 1)
    print(f"   Saved: {os.path.basename(filename)}")

save_raster(os.path.join(output_dir, "Jaipur_RH.tif"), rh, lst_meta)
save_raster(os.path.join(output_dir, "Jaipur_Tmrt_shade.tif"), tmrt_shade_c, lst_meta)
save_raster(os.path.join(output_dir, "Jaipur_Tmrt_sun.tif"), tmrt_sun_c, lst_meta)
save_raster(os.path.join(output_dir, "Jaipur_UTCI_shade.tif"), utci_shade, lst_meta)
save_raster(os.path.join(output_dir, "Jaipur_UTCI_sun.tif"), utci_sun, lst_meta)

print("7. Generating UTCI Heat Stress Maps...")
# Create a beautiful subplotted figure
fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=150)
fig.suptitle("Jaipur Microclimate and UTCI Heat Stress Analysis (May)", fontsize=18, fontweight='bold', y=0.98)

# Color maps
temp_cmap = "inferno"

# Panel 1: LST
im1 = axes[0, 0].imshow(lst, cmap=temp_cmap)
axes[0, 0].set_title("Land Surface Temperature (LST)", fontsize=13, fontweight='semibold')
fig.colorbar(im1, ax=axes[0, 0], label="Temperature (°C)")

# Panel 2: Air Temp
im2 = axes[0, 1].imshow(air_temp, cmap=temp_cmap)
axes[0, 1].set_title("Air Temperature (Ta)", fontsize=13, fontweight='semibold')
fig.colorbar(im2, ax=axes[0, 1], label="Temperature (°C)")

# Panel 3: Relative Humidity
im3 = axes[0, 2].imshow(rh, cmap="YlGnBu")
axes[0, 2].set_title("Relative Humidity (RH)", fontsize=13, fontweight='semibold')
fig.colorbar(im3, ax=axes[0, 2], label="Humidity (%)")

# Custom colormap for UTCI stress classes
# Bounds: Cold Stress (<9), No Thermal Stress (9-26), Moderate Heat Stress (26-32), Strong (32-38), Very Strong (38-46), Extreme (>46)
bounds = [-10, 9, 26, 32, 38, 46, 65]
colors = ['#4575b4', '#91bfdb', '#fee090', '#fdae61', '#f46d43', '#d73027']
utci_cmap = ListedColormap(colors)
norm = BoundaryNorm(bounds, utci_cmap.N)

# Panel 4: UTCI Shade
im4 = axes[1, 0].imshow(utci_shade, cmap=utci_cmap, norm=norm)
axes[1, 0].set_title("UTCI Thermal Stress (Shade)", fontsize=13, fontweight='semibold')
cbar4 = fig.colorbar(im4, ax=axes[1, 0], ticks=[0, 17.5, 29, 35, 42, 55.5])
cbar4.ax.set_yticklabels(['Cold Stress', 'No Stress', 'Moderate Heat', 'Strong Heat', 'Very Strong Heat', 'Extreme Heat'])

# Panel 5: UTCI Sun
im5 = axes[1, 1].imshow(utci_sun, cmap=utci_cmap, norm=norm)
axes[1, 1].set_title("UTCI Thermal Stress (Direct Sun)", fontsize=13, fontweight='semibold')
cbar5 = fig.colorbar(im5, ax=axes[1, 1], ticks=[0, 17.5, 29, 35, 42, 55.5])
cbar5.ax.set_yticklabels(['Cold Stress', 'No Stress', 'Moderate Heat', 'Strong Heat', 'Very Strong Heat', 'Extreme Heat'])

# Panel 6: Wind Speed
im6 = axes[1, 2].imshow(wind_speed, cmap="cividis")
axes[1, 2].set_title("Wind Speed (10m)", fontsize=13, fontweight='semibold')
fig.colorbar(im6, ax=axes[1, 2], label="Wind Speed (m/s)")

# Clean up axes
for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plot_output = os.path.join(work_dir, "Jaipur_UTCI_Stress_Map.png")
plt.savefig(plot_output, bbox_inches='tight')
plt.close()
print(f"8. Saved professional visualization map: {plot_output}")
print("UTCI calculation pipeline finished successfully!")
