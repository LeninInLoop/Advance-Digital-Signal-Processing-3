import numpy as np

class OrthogonalTransform:
    @staticmethod
    def generate_dct_orthonormal_matrix(N: int) -> np.ndarray:
        dct_matrix = np.zeros((N, N))
        factor = np.pi / (2 * N)
        for k in range(N):
            for n in range(N):
                if k == 0:
                    dct_matrix[k, n] = 1 / np.sqrt(N)
                else:
                    dct_matrix[k, n] = np.sqrt(2 / N) * np.cos((2 * n + 1) * k * factor)
        return dct_matrix

    @staticmethod
    def generate_dft_orthonormal_matrix(N: int) -> np.ndarray:
        dft_matrix = np.zeros((N, N), dtype=complex)
        for r in range(N):
            for n in range(N):
                dft_matrix[r, n] = (1 / np.sqrt(N)) * np.exp(-2j * np.pi * r * n / N)
        return dft_matrix

    @staticmethod
    def calculate_ro(orthogonal_matrix: np.ndarray) -> np.ndarray:
        num_rows = orthogonal_matrix.shape[0]
        ro_results = []
        for i in range(num_rows):
            phi_i = orthogonal_matrix[i, :]
            rho_i = np.convolve(phi_i, np.flip(np.conjugate(phi_i)), mode='full')
            ro_results.append(rho_i)
        return np.array(ro_results)

    @staticmethod
    def extract_positive_lags(ro_matrix: np.ndarray, N: int) -> np.ndarray:
        midpoint_index = N - 1
        positive_lags_matrix = ro_matrix[:, midpoint_index:]
        return positive_lags_matrix

    @staticmethod
    def calculate_w(orthogonal_matrix: np.ndarray) -> np.ndarray:
        N = orthogonal_matrix.shape[1]
        ro_matrix = OrthogonalTransform.calculate_ro(orthogonal_matrix)

        if ro_matrix.dtype == complex:
            ro_matrix = np.real(ro_matrix)

        w = OrthogonalTransform.extract_positive_lags(ro_matrix, N)
        w[:,1:] *= 2
        return w

class Helper:
    @staticmethod
    def print_matrix(matrix: np.ndarray, precision: int = 4):
        is_complex = np.iscomplexobj(matrix)

        if is_complex:
            format_str = f"{{: .{precision}f}}"
            rows = []
            for row in matrix:
                formatted_row = " ".join(
                    [format_str.format(x.real) + ('+' if x.imag >= 0 else '') + format_str.format(x.imag) + 'j' for x in
                     row])
                rows.append(f"| {formatted_row} |")
        else:
            format_str = f"{{: 0.{precision}f}}"
            rows = []
            for row in matrix:
                formatted_row = " ".join([format_str.format(x) for x in row])
                rows.append(f"| {formatted_row} |")

        print("\n".join(rows))

def main():
    N = 8

    dct_matrix = OrthogonalTransform.generate_dct_orthonormal_matrix(N)
    print("\nDCT Orthonormal Matrix:")
    Helper.print_matrix(dct_matrix)

    dct_ro = OrthogonalTransform.calculate_ro(dct_matrix)
    print("\nDCT Ro Matrix:")
    Helper.print_matrix(dct_ro)

    dct_w = OrthogonalTransform.calculate_w(dct_matrix)
    print("\nDCT W Matrix:")
    Helper.print_matrix(dct_w)

    dft_matrix = OrthogonalTransform.generate_dft_orthonormal_matrix(N)
    print("\nDFT Orthonormal Matrix:")
    Helper.print_matrix(dft_matrix)

    dft_ro = OrthogonalTransform.calculate_ro(dft_matrix)
    print("\nDFT Ro Matrix:")
    Helper.print_matrix(dft_ro)

    dft_w = OrthogonalTransform.calculate_w(dft_matrix)
    print("\nDFT W Matrix:")
    Helper.print_matrix(dft_w)

if __name__ == "__main__":
    main()