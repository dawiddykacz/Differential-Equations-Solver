import os
import shutil
import re
import argparse

import yaml
import numpy as np
import gc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader

# Słowniki używane do mapowania
MAPOWANIE = {
    "Convergence": "Funkcja straty vs l epok",
    "Loss_PDE": "Reziduum funkcji straty vs l epok",
    "loss_pde": "Reziduum funkcji straty vs l epok",
    "Loss PDE": "Reziduum funkcji straty vs l epok",
    "Loss_Conditions": "Czesc warunkow funkcji straty vs l epok",
    "Loss Conditions": "Czesc warunkow funkcji straty vs l epok",
    "Loss_Conditions_Data": "Czesc pomiarow funkcji straty vs l epok",
    "Loss Conditions Data": "Czesc pomiarow funkcji straty vs l epok",
    "Grad_PDE_Max_Data": "Maksymalny gradient (czesc pomiarow) reziduum funkcji straty vs l epok",
    "grad_pde_max_data": "Maksymalny gradient (czesc pomiarow) reziduum funkcji straty vs l epok",
    "Grad_PDE_Max_BC": "Maksymalny gradient (czesc warunkow) reziduum funkcji straty vs l epok",
    "grad_pde_max_bc": "Maksymalny gradient (czesc warunkow) reziduum funkcji straty vs l epok",
    "grad_pde_max (bc)": "Maksymalny gradient (czesc warunkow) reziduum funkcji straty vs l epok",
    "Grad PDE Max (BC)": "Maksymalny gradient (czesc warunkow) reziduum funkcji straty vs l epok",
    "Grad PDE Max (Data)": "Maksymalny gradient (czesc pomiarow) reziduum funkcji straty vs l epok",
    "Grad_BC_Mean": "Średni gradient czesci warunkow funkcji straty vs l epok",
    "grad_bc_mean": "Średni gradient czesci warunkow funkcji straty vs l epok",
    "Grad BC Mean": "Średni gradient czesci warunkow funkcji straty vs l epok",
    "Grad_Data_Mean": "Średni gradient czesci pomiarow funkcji straty vs l epok",
    "grad_data_mean": "Średni gradient czesci pomiarow funkcji straty vs l epok",
    "Grad Data Mean": "Średni gradient czesci pomiarow funkcji straty vs l epok",
    "Grad_Ratio_Mean_BC": "Stosunek sredniego gradientu PDE do warunkow vs l epok",
    "grad_ratio_mean_bc": "Stosunek sredniego gradientu PDE do warunkow vs l epok",
    "Grad Ratio Mean (PDE vs BC)": "Stosunek sredniego gradientu PDE do warunkow vs l epok",
    "Grad_Ratio_Max_BC": "Stosunek maksymalnego gradientu PDE do warunkow vs l epok",
    "grad_ratio_max_bc": "Stosunek maksymalnego gradientu PDE do warunkow vs l epok",
    "Grad Ratio Max (PDE vs BC)": "Stosunek maksymalnego gradientu PDE do warunkow vs l epok",
    "Grad_Ratio_Max_To_Mean_BC": "Stosunek maksymalnego gradientu PDE do sredniego warunkow vs l epok",
    "grad_ratio_max_to_mean_bc": "Stosunek maksymalnego gradientu PDE do sredniego warunkow vs l epok",
    "Grad Ratio Max to Mean (PDE vs BC)": "Stosunek maksymalnego gradientu PDE do sredniego warunkow vs l epok",
    "Grad_Ratio_Mean_Data": "Stosunek sredniego gradientu PDE do pomiarow vs l epok",
    "grad_ratio_mean_data": "Stosunek sredniego gradientu PDE do pomiarow vs l epok",
    "Grad Ratio Mean (PDE vs Data)": "Stosunek sredniego gradientu PDE do pomiarow vs l epok",
    "Grad_Ratio_Max_Data": "Stosunek maksymalnego gradientu PDE do pomiarow vs l epok",
    "grad_ratio_max_data": "Stosunek maksymalnego gradientu PDE do pomiarow vs l epok",
    "Grad Ratio Max (PDE vs Data)": "Stosunek maksymalnego gradientu PDE do pomiarow vs l epok",
    "Grad_Ratio_Max_To_Mean_Data": "Stosunek maksymalnego gradientu PDE do sredniego pomiarow vs l epok",
    "grad_ratio_max_to_mean_data": "Stosunek maksymalnego gradientu PDE do sredniego pomiarow vs l epok",
    "Grad Ratio Max to Mean (PDE vs Data)": "Stosunek maksymalnego gradientu PDE do sredniego pomiarow vs l epok",
    "Network_Stiffness": "Sztywnosc vs l epok",
    "Network Stiffness": "Sztywnosc vs l epok",
    "Mean square error": "Blad sredniokwadratowy vs l epok",
    "loss_bc": "Czesc warunkow funkcji straty vs l epok",
    "loss_data": "Czesc pomiarow funkcji straty vs l epok",
    "Trainable variable_variable_0_value": "Wartosc parametru dyfuzji vs l epok",
    "Trainable variable_abs_error_variable_0_value": "Wartosc bledu absolutnego parametru dyfuzji vs l epok",
}

PLOT_GROUPS = {
    "1 przyklad Podejscie_1": ["1.1.a", "1.1.b1", "1.1.b2", "1.1.c", "1.1.d1", "1.1.d2", "1.1.e1", "1.1.e2"],
    "1 przyklad Podejscie_2": ["1.2.a", "1.2.b1", "1.2.b2", "1.2.c", "1.2.d1", "1.2.d2", "1.2.e1", "1.2.e2"],
    "2 przyklad Podejscie_1": ["2.1.a", "2.1.b1", "2.1.b2", "2.1.c", "2.1.d1", "2.1.d2", "2.1.e1", "2.1.e2"],
    "2 przyklad Podejscie_2": ["2.2.a", "2.2.b1", "2.2.b2", "2.2.c", "2.2.d1", "2.2.d2", "2.2.e1", "2.2.e2"],
    "3 przyklad Podejscie_1": ["3.1.a", "3.1.b1", "3.1.b2", "3.1.c", "3.1.d1", "3.1.d2", "3.1.e1", "3.1.e2"],
    "3 przyklad Podejscie_2": ["3.2.a", "3.2.b1", "3.2.b2", "3.2.c", "3.2.d1", "3.2.d2", "3.2.e1", "3.2.e2"],
}


def get_name_mapped(name: str) -> str | None:
    first_part = name.split(" ")[0]

    if "simple" in name:
        second_part = "1"
    else:
        second_part = "2"

    is_pde_1 = True
    if "weight_pde" in name:
        is_pde_1 = bool(re.search(r"weight_pde 1(?!\d|\.)", name))

    is_data_1 = True
    if "weight_data" in name or "weight_conditions" in name:
        is_data_1 = bool(re.search(r"(weight_data|weight_conditions) 1(?!\d|\.)", name))

    is_wang = "wang" in name
    is_fix_grad = "fix grad" in name

    if is_wang:
        if is_fix_grad:
            if is_pde_1:
                third_part = "e2"
            else:
                third_part = "e1"
        else:
            if is_pde_1 and is_data_1:
                third_part = "c"
            elif is_pde_1:
                third_part = "d2"
            else:
                third_part = "d1"
    else:
        if is_pde_1 and is_data_1:
            third_part = "a"
        elif is_pde_1:
            third_part = "b2"
        else:
            third_part = "b1"

    try:
        int(first_part)
        int(second_part)
    except ValueError:
        return None

    return f"{first_part}.{second_part}.{third_part}"


def map_and_clean_folders(output_folder: str):
    """Krok 3: Zmienia nazwy folderów i usuwa duplikaty/niepasujące"""
    used_names = set()
    for item in os.listdir(output_folder):
        item_path = os.path.join(output_folder, item)
        if not os.path.isdir(item_path):
            continue

        mapped_name = get_name_mapped(item)

        # Jeśli nazwa pomyślnie zmapowana i nie ma jeszcze takiego folderu
        if mapped_name and mapped_name is not None and mapped_name not in used_names:
            new_path = os.path.join(output_folder, mapped_name)
            if not os.path.exists(new_path):
                os.rename(item_path, new_path)
                used_names.add(mapped_name)
                print(f"Zmapowano folder: '{item}' -> '{mapped_name}'")
            else:
                shutil.rmtree(item_path)
                print(f"Usunięto (kolizja z innym): {item}")
        else:
            # Duplikaty (mapped_name in used_names) lub błędne mapowanie
            shutil.rmtree(item_path)
            print(f"Usunięto duplikat / śmieciowy folder: {item}")


def rename_files_in_folder(folder_path: str):
    """Krok 4: Mapuje nazwy plików wykresów, usuwa pliki których nie da się zmapować (zostawia yaml)"""
    if not os.path.exists(folder_path):
        return

    pliki = os.listdir(folder_path)
    grupy = {}

    for plik in pliki:
        sciezka = os.path.join(folder_path, plik)
        if not os.path.isfile(sciezka):
            continue

        nazwa, rozszerzenie = os.path.splitext(plik)
        nazwa = nazwa.strip()
        nazwa_lower = nazwa.lower()
        dopasowano = False

        # 1. Szukamy dopasowania
        for klucz in MAPOWANIE.keys():
            klucz_lower = klucz.lower()
            if nazwa_lower == klucz_lower:
                grupy.setdefault((klucz, rozszerzenie), []).append((plik, None))
                dopasowano = True
                break
            elif nazwa_lower.startswith(klucz_lower + "-"):
                sufiks = nazwa_lower[len(klucz_lower) + 1:]
                if sufiks.isdigit():
                    grupy.setdefault((klucz, rozszerzenie), []).append((plik, int(sufiks)))
                    dopasowano = True
                    break

        # 2. Sprawdzamy czy plik nie został wcześniej zmapowany
        if not dopasowano:
            for wartosc in MAPOWANIE.values():
                wartosc_lower = wartosc.lower()
                if nazwa_lower == wartosc_lower or nazwa_lower.startswith(f"{wartosc_lower} - zoom "):
                    dopasowano = True
                    break

        # 3. Usuwamy pliki których nie udało się zmapować (nie dotyczy yaml/yml)
        if not dopasowano:
            if plik.lower().endswith(('.yaml', '.yml')):
                continue
            os.remove(sciezka)

    # 4. Nadawanie nowych nazw i suffiksów zoom
    for (klucz, rozszerzenie), lista_plikow in grupy.items():
        lista_plikow.sort(key=lambda x: (x[1] is not None, x[1] if x[1] is not None else 0))
        nowa_nazwa_bazowa = MAPOWANIE[klucz]
        licznik_zoom = 1

        for oryginalny_plik, numer_sufiksu in lista_plikow:
            if numer_sufiksu is None:
                nowa_nazwa = f"{nowa_nazwa_bazowa}{rozszerzenie}"
            else:
                nowa_nazwa = f"{nowa_nazwa_bazowa} - zoom {licznik_zoom}{rozszerzenie}"
                licznik_zoom += 1

            if oryginalny_plik != nowa_nazwa:
                stara_sciezka = os.path.join(folder_path, oryginalny_plik)
                nowa_sciezka = os.path.join(folder_path, nowa_nazwa)
                try:
                    os.replace(stara_sciezka, nowa_sciezka)
                except Exception as e:
                    print(f"BŁĄD przy zmianie {oryginalny_plik}: {e}")


def load_save_data(folder_path: str):
    file_path = os.path.join(folder_path, 'save_data.yml')
    print(f"loading {file_path}")

    if not os.path.isfile(file_path):
        return None

    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = yaml.load(file, Loader=SafeLoader)

            if isinstance(data, dict):
                return {k: v for k, v in data.items() if k in MAPOWANIE}

            return data
    except Exception as e:
        print(f"Błąd pliku YAML ({file_path}): {e}")
        return None


def dir_data(base_folder: str):
    items = os.listdir(base_folder)
    data = dict()
    for item in items:
        path = os.path.join(base_folder, item)
        if os.path.isdir(path):
            d = load_save_data(path)
            if d is not None:
                data[item] = d
                print(f"Loaded {path}")
    return data


def find_elbow_index(y_values):
    if len(y_values) < 10: return 0

    y_vals = np.array(y_values)
    min_y, max_y = y_vals.min(), y_vals.max()
    val_range = max_y - min_y
    if val_range == 0: return 0

    y_norm = (y_vals - min_y) / val_range
    x_norm = np.linspace(0, 1, len(y_values))

    dy = y_norm[-1] - y_norm[0]
    denominator = np.sqrt(dy ** 2 + 1)

    dist = np.abs(dy * x_norm - y_norm + y_norm[0]) / denominator

    return int(np.argmax(dist))


def get_mapped_stat_name(stat_name: str):
    mapping_lower = {k.lower(): v for k, v in MAPOWANIE.items()}
    return mapping_lower.get(stat_name.lower())


# Pomocnicza funkcja do przypisania koloru
def get_color_kwargs(folder_id: str) -> dict:
    # Sprawdza, czy nazwa kończy się na ".c" (np. 1.1.c, 2.2.c)
    if folder_id.endswith(".c"):
        return {"color": "orange", "zorder": 10}  # zawsze na pomarańczowo i na wierzchu
    return {}


def plot_merged_statistics(data, output_folder, max_zooms=3):
    if not data:
        return

    os.makedirs(output_folder, exist_ok=True)
    all_statistics = set()
    for stats in data.values():
        all_statistics.update(stats.keys())

    for stat_name in all_statistics:
        plot_lines = []
        for folder_id, stats in data.items():
            if stat_name in stats:
                x = stats[stat_name].get("x", [])
                y = stats[stat_name].get("y", [])
                if x and y:
                    plot_lines.append((folder_id, x, y))

        if not plot_lines:
            continue

        display_name = get_mapped_stat_name(stat_name)
        if display_name is None:
            continue

        safe_filename = display_name.replace("/", "_").replace("\\", "_").replace(" ", "_")

        # Pełny układ
        fig, ax = plt.subplots(figsize=(12, 7))
        for folder_id, x, y in plot_lines:
            ax.plot(x, y, label=folder_id, marker='.', markersize=4, **get_color_kwargs(folder_id))

        ax.set_title(f"{display_name} (Pełny układ)", fontsize=14, pad=15)
        ax.set_xlabel("Oś X", fontsize=12)
        ax.set_ylabel("Wartość", fontsize=12)
        ax.legend(title="ID Folderu", bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.7)
        fig.tight_layout()
        fig.savefig(os.path.join(output_folder, f"{safe_filename}.png"), dpi=150)

        fig.clf()
        plt.close(fig)

        # Zoomy
        current_start_idx = 0
        total_points = len(plot_lines[0][1])

        for zoom_level in range(1, max_zooms + 1):
            elbow_indices = []
            for folder_id, x, y in plot_lines:
                current_y = y[current_start_idx:]
                elbow_indices.append(find_elbow_index(current_y))

            if not elbow_indices:
                break
            avg_elbow_step = int(sum(elbow_indices) / len(elbow_indices))
            if avg_elbow_step <= 0:
                break

            current_start_idx += avg_elbow_step
            max_allowed_idx = int(total_points * 0.95)
            current_start_idx = min(current_start_idx, max_allowed_idx)

            fig, ax = plt.subplots(figsize=(12, 7))
            for folder_id, x, y in plot_lines:
                ax.plot(
                    x[current_start_idx:],
                    y[current_start_idx:],
                    label=folder_id,
                    marker='.',
                    markersize=4,
                    **get_color_kwargs(folder_id)
                )

            ax.set_title(f"{display_name} (Zoom {zoom_level})", fontsize=14, pad=15)
            ax.set_xlabel("Oś X", fontsize=12)
            ax.set_ylabel("Wartość", fontsize=12)
            ax.legend(title="ID Folderu", bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, linestyle='--', alpha=0.7)
            fig.tight_layout()
            fig.savefig(os.path.join(output_folder, f"{safe_filename}_zoom_{zoom_level}.png"), dpi=150)

            fig.clf()
            plt.close(fig)

            if current_start_idx >= max_allowed_idx:
                break

        gc.collect()


def plot_subplots_for_all_groups(data, groups, output_folder, max_zooms=3):
    if not data:
        return

    os.makedirs(output_folder, exist_ok=True)
    all_statistics = set()
    for stats in data.values():
        all_statistics.update(stats.keys())

    group_names = list(groups.keys())
    n_groups = len(group_names)

    cols = 2
    rows = (n_groups + cols - 1) // cols

    for stat_name in all_statistics:
        display_name = get_mapped_stat_name(stat_name)
        if display_name is None:
            continue

        safe_filename = display_name.replace("/", "_").replace("\\", "_").replace(" ", "_")

        all_lines = []
        for folder_id, stats in data.items():
            if stat_name in stats and "x" in stats[stat_name] and "y" in stats[stat_name]:
                all_lines.append(stats[stat_name]["y"])

        if not all_lines:
            continue

        total_points = len(all_lines[0])
        current_start_idx = 0

        for zoom_level in range(max_zooms + 1):
            fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows))
            axes = axes.flatten() if n_groups > 1 else [axes]

            tytul_glowny = f"{display_name}" + (" (Pełny układ)" if zoom_level == 0 else f" (Zoom {zoom_level})")
            fig.suptitle(tytul_glowny, fontsize=16, y=1.02)

            for idx, group_name in enumerate(group_names):
                ax = axes[idx]
                allowed_ids = groups[group_name]

                plotted_anything = False
                for folder_id in allowed_ids:
                    if folder_id in data and stat_name in data[folder_id]:
                        x = data[folder_id][stat_name].get("x", [])
                        y = data[folder_id][stat_name].get("y", [])
                        if x and y:
                            ax.plot(
                                x[current_start_idx:],
                                y[current_start_idx:],
                                label=folder_id,
                                marker='.',
                                markersize=4,
                                **get_color_kwargs(folder_id)
                            )
                            plotted_anything = True

                ax.set_title(group_name, fontsize=12)
                ax.set_xlabel("Oś X")
                ax.set_ylabel("Wartość")
                ax.grid(True, linestyle='--', alpha=0.7)
                if plotted_anything:
                    ax.legend(fontsize=9, loc='best')

            for idx in range(n_groups, len(axes)):
                axes[idx].set_visible(False)

            fig.tight_layout()
            nazwa_pliku = f"{safe_filename}.png" if zoom_level == 0 else f"{safe_filename}_zoom_{zoom_level}.png"
            fig.savefig(os.path.join(output_folder, nazwa_pliku), dpi=150, bbox_inches='tight')
            plt.close(fig)

            elbow_indices = [find_elbow_index(y[current_start_idx:]) for y in all_lines]
            if not elbow_indices:
                break
            avg_elbow_step = int(sum(elbow_indices) / len(elbow_indices))
            if avg_elbow_step <= 0:
                break

            current_start_idx += avg_elbow_step
            max_allowed_idx = int(total_points * 0.95)
            current_start_idx = min(current_start_idx, max_allowed_idx)

            if current_start_idx >= max_allowed_idx:
                break

        gc.collect()


def _format_sci_compact(val: float) -> str:
    if not np.isfinite(val) or val <= 0:
        return "0"
    exp = int(np.floor(np.log10(val)))
    mant = val / (10 ** exp)
    return f"{mant:.1f}e{exp:+d}"


def _format_ratio(val: float) -> str:
    if not np.isfinite(val):
        return "-"
    if val < 0.1:
        return f"{val:.2f}×"
    if val < 100:
        return f"{val:.1f}×"
    return f"{val:.0f}×"


def plot_mse_quantile_heatmaps(data: dict, output_folder: str, stat_name: str = "Mean square error", tail_fraction: float = 0.5):
    """Generuje dwie heatmapy diagnostyczne dla MSE:
    1) heatmap_mse_quantiles.png: min (cały trening), p50, p75, p90, p95 (druga połowa treningu), last (ostatnia epoka).
    2) heatmap_mse_stability_ratios.png: krotności p75/p50, p90/p50, p95/p50, last/p50 oraz last/min.
    """
    if not data:
        return

    rows = []
    for folder_id in sorted(data.keys()):
        stats = data[folder_id]
        if stat_name not in stats:
            continue
        y_raw = stats[stat_name].get("y", [])
        if not y_raw:
            continue
        mse = np.asarray(y_raw, dtype=np.float64)
        start_idx = min(int(len(mse) * (1.0 - tail_fraction)), max(len(mse) - 1, 0))
        tail = mse[start_idx:]
        rows.append((
            folder_id,
            float(np.min(mse)),
            float(np.percentile(tail, 50)),
            float(np.percentile(tail, 75)),
            float(np.percentile(tail, 90)),
            float(np.percentile(tail, 95)),
            float(mse[-1]),
            start_idx + 1,
            len(mse),
        ))

    if not rows:
        return

    os.makedirs(output_folder, exist_ok=True)
    row_labels = [r[0] for r in rows]
    ep_start = rows[0][7]
    ep_end = rows[0][8]
    tail_label = f"ep. {ep_start}–{ep_end}"

    # Linie oddzielające grupy (np. 1.x / 2.x / 3.x)
    group_boundaries = []
    prev_group = row_labels[0].split(".")[0]
    for idx, lbl in enumerate(row_labels[1:], start=1):
        curr_group = lbl.split(".")[0]
        if curr_group != prev_group:
            group_boundaries.append(idx)
            prev_group = curr_group

    # --- Heatmapa 1: wartości MSE (min, p50, p75, p90, p95, last) ---
    col_labels = [
        "MSE min\n(cały trening)",
        f"MSE p50\n({tail_label})",
        f"MSE p75\n({tail_label})",
        f"MSE p90\n({tail_label})",
        f"MSE p95\n({tail_label})",
        f"MSE last\n(ep. {ep_end})",
    ]
    mat = np.array([[r[1], r[2], r[3], r[4], r[5], r[6]] for r in rows], dtype=np.float64)
    positive = mat[mat > 0]
    if positive.size == 0:
        return
    vmin = float(np.min(positive))
    vmax = float(np.max(positive))
    if vmin == vmax:
        vmax = vmin * 10.0
    mat_plot = np.clip(mat, vmin, vmax)

    fig_h = max(4.8, 0.58 * len(row_labels) + 2.0)
    fig, ax = plt.subplots(figsize=(11.8, fig_h))
    cmap = plt.get_cmap("viridis_r")
    im = ax.imshow(mat_plot, aspect="auto", cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax))

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9.8, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5)
    ax.set_ylabel("ID Folderu", fontsize=11, fontweight="bold")
    ax.set_title(f"Podsumowanie metryk MSE — min, p50, p75, p90, p95, last ({tail_label})", fontsize=13, fontweight="bold", pad=14)

    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for b in group_boundaries:
        ax.axhline(b - 0.5, color="#1a1a1a", linewidth=2.2)

    log_min, log_max = np.log10(vmin), np.log10(vmax)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            frac = (np.log10(max(val, vmin)) - log_min) / (log_max - log_min)
            txt_color = "#111111" if frac < 0.52 else "white"
            ax.text(j, i, _format_sci_compact(val), ha="center", va="center",
                    color=txt_color, fontsize=9.3, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("MSE (skala logarytmiczna; niżej = lepiej)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "heatmap_mse_quantiles.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Heatmapa 2: stabilność / zniekształcenie przez piki ---
    ratio_cols = ["p75 / p50", "p90 / p50", "p95 / p50", "last / p50", "last / min"]
    ratio_mat = np.full((len(rows), len(ratio_cols)), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        _, r_min, p50, p75, p90, p95, last, _, _ = r
        if p50 > 0:
            ratio_mat[i, 0] = p75 / p50
            ratio_mat[i, 1] = p90 / p50
            ratio_mat[i, 2] = p95 / p50
            ratio_mat[i, 3] = last / p50
        if r_min > 0:
            ratio_mat[i, 4] = last / r_min

    valid_ratios = ratio_mat[np.isfinite(ratio_mat) & (ratio_mat > 0)]
    if valid_ratios.size > 0:
        r_vmin = min(0.1, float(np.min(valid_ratios)))
        r_vmax = max(100.0, min(float(np.max(valid_ratios)), 1000.0))
        ratio_plot = np.clip(np.where(np.isfinite(ratio_mat) & (ratio_mat > 0), ratio_mat, 1.0), r_vmin, r_vmax)

        fig, ax = plt.subplots(figsize=(10.2, fig_h))
        cmap_r = plt.get_cmap("magma_r")
        im_r = ax.imshow(ratio_plot, aspect="auto", cmap=cmap_r, norm=LogNorm(vmin=r_vmin, vmax=r_vmax))

        ax.set_xticks(np.arange(len(ratio_cols)))
        ax.set_xticklabels(ratio_cols, fontsize=10.5, fontweight="bold")
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=10.5)
        ax.set_ylabel("ID Folderu", fontsize=11, fontweight="bold")
        ax.set_title(f"Stabilność i zniekształcenie przez piki ({tail_label})", fontsize=13, fontweight="bold", pad=14)

        ax.set_xticks(np.arange(-0.5, len(ratio_cols), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        for b in group_boundaries:
            ax.axhline(b - 0.5, color="#1a1a1a", linewidth=2.2)

        for i in range(ratio_mat.shape[0]):
            for j in range(ratio_mat.shape[1]):
                val = ratio_mat[i, j]
                txt_color = "#111111" if (not np.isfinite(val) or val < 3.5) else "white"
                ax.text(j, i, _format_ratio(val), ha="center", va="center",
                        color=txt_color, fontsize=9.3, fontweight="bold")

        cbar_r = fig.colorbar(im_r, ax=ax, pad=0.03)
        cbar_r.set_label("Krotność (1× = brak piku; wyżej = większe wahania)", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(output_folder, "heatmap_mse_stability_ratios.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # --- Zapis wartości numerycznych do pliku YAML ---
    summary_dict = {}
    for r in rows:
        folder_id, r_min, p50, p75, p90, p95, last, s_ep, e_ep = r
        summary_dict[folder_id] = {
            "total_epochs": int(e_ep),
            "tail_start_epoch": int(s_ep),
            "mse_min": r_min,
            "mse_p50": p50,
            "mse_p75": p75,
            "mse_p90": p90,
            "mse_p95": p95,
            "mse_last": last,
            "ratio_p75_to_p50": (p75 / p50) if p50 > 0 else None,
            "ratio_p90_to_p50": (p90 / p50) if p50 > 0 else None,
            "ratio_p95_to_p50": (p95 / p50) if p50 > 0 else None,
            "ratio_last_to_p50": (last / p50) if p50 > 0 else None,
            "ratio_last_to_min": (last / r_min) if r_min > 0 else None,
        }

    yml_path = os.path.join(output_folder, "mse_quantiles_summary.yml")
    with open(yml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(summary_dict, f, sort_keys=False, allow_unicode=True)

    gc.collect()


def process_all_data(output_folder: str):
    # Krok 1: Mapowanie i czyszczenie podfolderów
    print("\n--- Mapowanie i czyszczenie podfolderów ---")
    map_and_clean_folders(output_folder)

    # Krok 2: Generowanie wykresów bezpośrednio z plików .yaml (bez kopiowania/zmiany nazw starych obrazków)
    print("\n--- Tworzenie folderów zbiorczych z wykresami z .yaml ---")
    collected_data = dir_data(output_folder)
    print("\nLoaded data")
    base_output_folder = os.path.join(output_folder, "wykresy_wynikowe")

    if os.path.exists(base_output_folder):
        shutil.rmtree(base_output_folder)
    os.makedirs(base_output_folder, exist_ok=True)

    for group_name, allowed_ids in PLOT_GROUPS.items():
        grouped_data = {folder_id: stats for folder_id, stats in collected_data.items() if folder_id in allowed_ids}

        if grouped_data:
            print(f"Generuję wykresy dla grupy: {group_name} ...")
            group_output_folder = os.path.join(base_output_folder, group_name)
            plot_merged_statistics(grouped_data, group_output_folder, max_zooms=20)

    if collected_data:
        print("Generuję wykresy siatkowe (zbiorcze podział na grupy) ...")
        grid_output_folder = os.path.join(base_output_folder, "Wszystkie_podejscia_Siatka")
        plot_subplots_for_all_groups(collected_data, PLOT_GROUPS, grid_output_folder, max_zooms=20)

        print("Generuję heatmapy kwantyli MSE (min, p50, p75, p90, p95, last) ...")
        heatmap_output_folder = os.path.join(base_output_folder, "Heatmaps_MSE")
        plot_mse_quantile_heatmaps(collected_data, heatmap_output_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Przetwarzanie danych z podanej ścieżki.")
    parser.add_argument("data_path", nargs="?", default="../plot/w", type=str, help="Ścieżka do katalogu z danymi")

    args = parser.parse_args()

    process_all_data(args.data_path)
    print("\nGotowe!")
