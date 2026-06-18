cmake_minimum_required(VERSION 3.14)

project(bhz_moire_fci_ed_cpp LANGUAGES CXX)

find_package(Eigen3 REQUIRED)

option(USE_SLEPC "Enable PETSc/SLEPc eigensolver backend" OFF)
message(STATUS "USE_SLEPC=${USE_SLEPC}")
message(STATUS "PETSC_DIR=$ENV{PETSC_DIR}")
message(STATUS "PETSC_ARCH=$ENV{PETSC_ARCH}")
message(STATUS "SLEPC_DIR=$ENV{SLEPC_DIR}")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../external/spectra/include/Spectra/HermEigsSolver.h")
    set(ED_SPECTRA_DEFAULT ON)
else()
    set(ED_SPECTRA_DEFAULT OFF)
endif()
option(ED_USE_SPECTRA "Build Spectra sparse eigensolver backend" ${ED_SPECTRA_DEFAULT})

if(ED_USE_SPECTRA)
    set(ED_SPECTRA_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../external/spectra/include")
    if(NOT EXISTS "${ED_SPECTRA_INCLUDE_DIR}/Spectra/HermEigsSolver.h")
        message(FATAL_ERROR "ED_USE_SPECTRA=ON but Spectra headers were not found under external/spectra/include")
    endif()
endif()

if(USE_SLEPC)
    find_package(PkgConfig QUIET)
    set(ED_SLEPC_INCLUDE_DIRS "")
    set(ED_SLEPC_LIBRARY_DIRS "")
    set(ED_SLEPC_LIBRARIES "")
    set(ED_SLEPC_COMPILE_OPTIONS "")
    set(ED_SLEPC_LINK_OPTIONS "")

    if(PkgConfig_FOUND)
        pkg_check_modules(ED_PKG_PETSC QUIET PETSc)
        pkg_check_modules(ED_PKG_SLEPC QUIET SLEPc)
        if(ED_PKG_PETSC_FOUND AND ED_PKG_SLEPC_FOUND)
            message(STATUS "Found PETSc/SLEPc via pkg-config")
            set(ED_SLEPC_INCLUDE_DIRS ${ED_PKG_PETSC_INCLUDE_DIRS} ${ED_PKG_SLEPC_INCLUDE_DIRS})
            set(ED_SLEPC_LIBRARY_DIRS ${ED_PKG_PETSC_LIBRARY_DIRS} ${ED_PKG_SLEPC_LIBRARY_DIRS})
            set(ED_SLEPC_LIBRARIES ${ED_PKG_SLEPC_LIBRARIES} ${ED_PKG_PETSC_LIBRARIES})
            set(ED_SLEPC_COMPILE_OPTIONS ${ED_PKG_PETSC_CFLAGS_OTHER} ${ED_PKG_SLEPC_CFLAGS_OTHER})
            set(ED_SLEPC_LINK_OPTIONS ${ED_PKG_PETSC_LDFLAGS_OTHER} ${ED_PKG_SLEPC_LDFLAGS_OTHER})
        endif()
    endif()

    if(NOT ED_SLEPC_LIBRARIES)
        if("$ENV{PETSC_DIR}" STREQUAL "" OR "$ENV{PETSC_ARCH}" STREQUAL "" OR "$ENV{SLEPC_DIR}" STREQUAL "")
            message(FATAL_ERROR "USE_SLEPC=ON requires PETSC_DIR, PETSC_ARCH, and SLEPC_DIR if pkg-config is unavailable")
        endif()
        set(ED_PETSC_ARCH_DIR "$ENV{PETSC_DIR}/$ENV{PETSC_ARCH}")
        set(ED_SLEPC_ARCH_DIR "$ENV{SLEPC_DIR}/$ENV{PETSC_ARCH}")
        if(NOT EXISTS "${ED_PETSC_ARCH_DIR}/include/petsc.h")
            message(FATAL_ERROR "PETSc headers not found at ${ED_PETSC_ARCH_DIR}/include")
        endif()
        if(NOT EXISTS "$ENV{SLEPC_DIR}/include/slepceps.h" AND NOT EXISTS "${ED_SLEPC_ARCH_DIR}/include/slepceps.h")
            message(FATAL_ERROR "SLEPc headers not found under SLEPC_DIR=$ENV{SLEPC_DIR}")
        endif()
        message(STATUS "Using PETSc/SLEPc from environment variables")
        set(ED_SLEPC_INCLUDE_DIRS
            "$ENV{PETSC_DIR}/include"
            "${ED_PETSC_ARCH_DIR}/include"
            "$ENV{SLEPC_DIR}/include"
            "${ED_SLEPC_ARCH_DIR}/include"
        )
        set(ED_SLEPC_LIBRARY_DIRS
            "${ED_SLEPC_ARCH_DIR}/lib"
            "${ED_PETSC_ARCH_DIR}/lib"
        )
        set(ED_SLEPC_LIBRARIES slepc petsc)
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(ed_basis
    src/Basis.cpp
    src/DenseDiagonalization.cpp
    src/DenseSpectrumRunner.cpp
    src/DensityOperatorInput.cpp
    src/DispersionInput.cpp
    src/FermionOps.cpp
    src/HamiltonianTermInput.cpp
    src/ManyBodyChern.cpp
    src/MomentumSector.cpp
    src/OperatorApply.cpp
    src/PhysicalManyBodyOverlap.cpp
    src/SectorHamiltonianBuilder.cpp
    src/SpinfulBasis.cpp
    src/SpinfulDecoupledHamiltonian.cpp
    src/SpinfulFermionOps.cpp
    src/SpinfulInterspinHamiltonian.cpp
    src/SpinfulMomentumSector.cpp
    src/SparseDiagonalization.cpp
    src/SparseEigenMatrix.cpp
    src/SparseMatrixBuilder.cpp
    src/StructureFactor.cpp
    src/TwistOrbitalOverlapInput.cpp
)

target_include_directories(ed_basis
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(ed_basis PUBLIC Eigen3::Eigen)
if(ED_USE_SPECTRA)
    target_include_directories(ed_basis PUBLIC ${ED_SPECTRA_INCLUDE_DIR})
    target_compile_definitions(ed_basis PUBLIC ED_USE_SPECTRA=1)
endif()

enable_testing()

if(USE_SLEPC)
    add_library(ed_slepc_solver
        src/SlepcSolver.cpp
    )
    target_include_directories(ed_slepc_solver
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE
            ${ED_SLEPC_INCLUDE_DIRS}
    )
    target_compile_options(ed_slepc_solver PRIVATE ${ED_SLEPC_COMPILE_OPTIONS})
    target_link_directories(ed_slepc_solver PRIVATE ${ED_SLEPC_LIBRARY_DIRS})
    target_link_options(ed_slepc_solver PRIVATE ${ED_SLEPC_LINK_OPTIONS})
    target_link_libraries(ed_slepc_solver PUBLIC ed_basis PRIVATE ${ED_SLEPC_LIBRARIES})
endif()

add_executable(test_orbital tests/test_orbital.cpp)
target_link_libraries(test_orbital PRIVATE ed_basis)
add_test(NAME test_orbital COMMAND test_orbital)

add_executable(test_basis tests/test_basis.cpp)
target_link_libraries(test_basis PRIVATE ed_basis)
add_test(NAME test_basis COMMAND test_basis)

add_executable(test_momentum_sector tests/test_momentum_sector.cpp)
target_link_libraries(test_momentum_sector PRIVATE ed_basis)
add_test(NAME test_momentum_sector COMMAND test_momentum_sector)

add_executable(test_spinful_basis tests/test_spinful_basis.cpp)
target_link_libraries(test_spinful_basis PRIVATE ed_basis)
add_test(NAME test_spinful_basis COMMAND test_spinful_basis)

add_executable(test_spinful_momentum_sector tests/test_spinful_momentum_sector.cpp)
target_link_libraries(test_spinful_momentum_sector PRIVATE ed_basis)
add_test(NAME test_spinful_momentum_sector COMMAND test_spinful_momentum_sector)

add_executable(test_spinful_fermion_ops tests/test_spinful_fermion_ops.cpp)
target_link_libraries(test_spinful_fermion_ops PRIVATE ed_basis)
add_test(NAME test_spinful_fermion_ops COMMAND test_spinful_fermion_ops)

add_executable(test_spinful_decoupled_hamiltonian tests/test_spinful_decoupled_hamiltonian.cpp)
target_link_libraries(test_spinful_decoupled_hamiltonian PRIVATE ed_basis)
add_test(NAME test_spinful_decoupled_hamiltonian COMMAND test_spinful_decoupled_hamiltonian)

add_executable(test_spinful_interspin_hamiltonian tests/test_spinful_interspin_hamiltonian.cpp)
target_link_libraries(test_spinful_interspin_hamiltonian PRIVATE ed_basis)
target_compile_definitions(test_spinful_interspin_hamiltonian PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_spinful_interspin_hamiltonian COMMAND test_spinful_interspin_hamiltonian)

add_executable(test_spinful_interspin_direct_data tests/test_spinful_interspin_direct_data.cpp)
target_link_libraries(test_spinful_interspin_direct_data PRIVATE ed_basis)
target_compile_definitions(test_spinful_interspin_direct_data PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_spinful_interspin_direct_data COMMAND test_spinful_interspin_direct_data)

add_executable(test_spinful_lambda0_realdata tests/test_spinful_lambda0_realdata.cpp)
target_link_libraries(test_spinful_lambda0_realdata PRIVATE ed_basis)
target_compile_definitions(test_spinful_lambda0_realdata PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_spinful_lambda0_realdata COMMAND test_spinful_lambda0_realdata)

add_executable(test_spinful_lambda_small tests/test_spinful_lambda_small.cpp)
target_link_libraries(test_spinful_lambda_small PRIVATE ed_basis)
target_compile_definitions(test_spinful_lambda_small PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_spinful_lambda_small COMMAND test_spinful_lambda_small)

add_executable(test_fermion_ops tests/test_fermion_ops.cpp)
target_link_libraries(test_fermion_ops PRIVATE ed_basis)
add_test(NAME test_fermion_ops COMMAND test_fermion_ops)

add_executable(test_sparse_matrix_builder tests/test_sparse_matrix_builder.cpp)
target_link_libraries(test_sparse_matrix_builder PRIVATE ed_basis)
add_test(NAME test_sparse_matrix_builder COMMAND test_sparse_matrix_builder)

add_executable(test_sector_hamiltonian_builder tests/test_sector_hamiltonian_builder.cpp)
target_link_libraries(test_sector_hamiltonian_builder PRIVATE ed_basis)
add_test(NAME test_sector_hamiltonian_builder COMMAND test_sector_hamiltonian_builder)

add_executable(test_dense_diagonalization tests/test_dense_diagonalization.cpp)
target_link_libraries(test_dense_diagonalization PRIVATE ed_basis)
add_test(NAME test_dense_diagonalization COMMAND test_dense_diagonalization)

add_executable(test_noninteracting_qwz_dispersion tests/test_noninteracting_qwz_dispersion.cpp)
target_link_libraries(test_noninteracting_qwz_dispersion PRIVATE ed_basis)
target_compile_definitions(test_noninteracting_qwz_dispersion PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_noninteracting_qwz_dispersion COMMAND test_noninteracting_qwz_dispersion)

add_executable(test_hamiltonian_term_input tests/test_hamiltonian_term_input.cpp)
target_link_libraries(test_hamiltonian_term_input PRIVATE ed_basis)
target_compile_definitions(test_hamiltonian_term_input PRIVATE ED_CPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME test_hamiltonian_term_input COMMAND test_hamiltonian_term_input)

add_executable(test_imported_qwz_projected_interaction tests/test_imported_qwz_projected_interaction.cpp)
target_link_libraries(test_imported_qwz_projected_interaction PRIVATE ed_basis)
target_compile_definitions(test_imported_qwz_projected_interaction PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_imported_qwz_projected_interaction COMMAND test_imported_qwz_projected_interaction)

add_executable(test_dense_spectrum_runner_helpers tests/test_dense_spectrum_runner_helpers.cpp)
target_link_libraries(test_dense_spectrum_runner_helpers PRIVATE ed_basis)
target_compile_definitions(test_dense_spectrum_runner_helpers PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_dense_spectrum_runner_helpers COMMAND test_dense_spectrum_runner_helpers)

add_executable(run_dense_spectrum apps/run_dense_spectrum.cpp)
target_link_libraries(run_dense_spectrum PRIVATE ed_basis)

add_executable(run_spectrum apps/run_dense_spectrum.cpp)
target_link_libraries(run_spectrum PRIVATE ed_basis)

add_executable(run_structure_factor apps/run_structure_factor.cpp)
target_link_libraries(run_structure_factor PRIVATE ed_basis)

add_executable(run_manybody_chern apps/run_manybody_chern.cpp)
target_link_libraries(run_manybody_chern PRIVATE ed_basis)

add_executable(export_interspin_direct_matrix apps/export_interspin_direct_matrix.cpp)
target_link_libraries(export_interspin_direct_matrix PRIVATE ed_basis)
target_compile_definitions(export_interspin_direct_matrix PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

add_executable(scan_spinful_lambda_small apps/scan_spinful_lambda_small.cpp)
target_link_libraries(scan_spinful_lambda_small PRIVATE ed_basis)
target_compile_definitions(scan_spinful_lambda_small PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

add_executable(analyze_spinless_parent_Nphi12 apps/analyze_spinless_parent_Nphi12.cpp)
target_link_libraries(analyze_spinless_parent_Nphi12 PRIVATE ed_basis)
target_compile_definitions(analyze_spinless_parent_Nphi12 PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

add_executable(analyze_spinless_parent_Nphi18 apps/analyze_spinless_parent_Nphi18.cpp)
target_link_libraries(analyze_spinless_parent_Nphi18 PRIVATE ed_basis)
target_compile_definitions(analyze_spinless_parent_Nphi18 PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

add_executable(test_manybody_chern_helpers tests/test_manybody_chern_helpers.cpp)
target_link_libraries(test_manybody_chern_helpers PRIVATE ed_basis)
add_test(NAME test_manybody_chern_helpers COMMAND test_manybody_chern_helpers)

add_executable(test_twist_orbital_overlap_input tests/test_twist_orbital_overlap_input.cpp)
target_link_libraries(test_twist_orbital_overlap_input PRIVATE ed_basis)
add_test(NAME test_twist_orbital_overlap_input COMMAND test_twist_orbital_overlap_input)

add_executable(test_physical_manybody_overlap tests/test_physical_manybody_overlap.cpp)
target_link_libraries(test_physical_manybody_overlap PRIVATE ed_basis)
add_test(NAME test_physical_manybody_overlap COMMAND test_physical_manybody_overlap)

add_executable(test_density_operator_input tests/test_density_operator_input.cpp)
target_link_libraries(test_density_operator_input PRIVATE ed_basis)
target_compile_definitions(test_density_operator_input PRIVATE ED_CPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME test_density_operator_input COMMAND test_density_operator_input)

add_executable(test_operator_apply tests/test_operator_apply.cpp)
target_link_libraries(test_operator_apply PRIVATE ed_basis)
add_test(NAME test_operator_apply COMMAND test_operator_apply)

add_executable(test_structure_factor tests/test_structure_factor.cpp)
target_link_libraries(test_structure_factor PRIVATE ed_basis)
target_compile_definitions(test_structure_factor PRIVATE ED_CPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME test_structure_factor COMMAND test_structure_factor)

if(ED_USE_SPECTRA)
    add_executable(test_sparse_diagonalization tests/test_sparse_diagonalization.cpp)
    target_link_libraries(test_sparse_diagonalization PRIVATE ed_basis)
    target_compile_definitions(test_sparse_diagonalization PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
    add_test(NAME test_sparse_diagonalization COMMAND test_sparse_diagonalization)
endif()

if(USE_SLEPC)
    add_executable(test_slepc_smoke tests/test_slepc_smoke.cpp)
    target_include_directories(test_slepc_smoke PRIVATE ${ED_SLEPC_INCLUDE_DIRS})
    target_compile_options(test_slepc_smoke PRIVATE ${ED_SLEPC_COMPILE_OPTIONS})
    target_link_directories(test_slepc_smoke PRIVATE ${ED_SLEPC_LIBRARY_DIRS})
    target_link_options(test_slepc_smoke PRIVATE ${ED_SLEPC_LINK_OPTIONS})
    target_link_libraries(test_slepc_smoke PRIVATE ${ED_SLEPC_LIBRARIES})
    add_test(NAME test_slepc_smoke COMMAND test_slepc_smoke)

    add_executable(test_slepc_ed_matrix_adapter tests/test_slepc_ed_matrix_adapter.cpp)
    target_include_directories(test_slepc_ed_matrix_adapter PRIVATE ${ED_SLEPC_INCLUDE_DIRS})
    target_compile_options(test_slepc_ed_matrix_adapter PRIVATE ${ED_SLEPC_COMPILE_OPTIONS})
    target_link_directories(test_slepc_ed_matrix_adapter PRIVATE ${ED_SLEPC_LIBRARY_DIRS})
    target_link_options(test_slepc_ed_matrix_adapter PRIVATE ${ED_SLEPC_LINK_OPTIONS})
    target_link_libraries(test_slepc_ed_matrix_adapter PRIVATE ed_slepc_solver ${ED_SLEPC_LIBRARIES})
    add_test(NAME test_slepc_ed_matrix_adapter COMMAND test_slepc_ed_matrix_adapter)

    add_executable(preflight_spinful_Nphi12 apps/preflight_spinful_Nphi12.cpp)
    target_include_directories(preflight_spinful_Nphi12 PRIVATE ${ED_SLEPC_INCLUDE_DIRS})
    target_compile_options(preflight_spinful_Nphi12 PRIVATE ${ED_SLEPC_COMPILE_OPTIONS})
    target_link_directories(preflight_spinful_Nphi12 PRIVATE ${ED_SLEPC_LIBRARY_DIRS})
    target_link_options(preflight_spinful_Nphi12 PRIVATE ${ED_SLEPC_LINK_OPTIONS})
    target_link_libraries(preflight_spinful_Nphi12 PRIVATE ed_slepc_solver ${ED_SLEPC_LIBRARIES})
    target_compile_definitions(preflight_spinful_Nphi12 PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

    add_executable(diagnose_spinful_eigenvectors_Nphi12 apps/diagnose_spinful_eigenvectors_Nphi12.cpp)
    target_include_directories(diagnose_spinful_eigenvectors_Nphi12 PRIVATE ${ED_SLEPC_INCLUDE_DIRS})
    target_compile_options(diagnose_spinful_eigenvectors_Nphi12 PRIVATE ${ED_SLEPC_COMPILE_OPTIONS})
    target_link_directories(diagnose_spinful_eigenvectors_Nphi12 PRIVATE ${ED_SLEPC_LIBRARY_DIRS})
    target_link_options(diagnose_spinful_eigenvectors_Nphi12 PRIVATE ${ED_SLEPC_LINK_OPTIONS})
    target_link_libraries(diagnose_spinful_eigenvectors_Nphi12 PRIVATE ed_slepc_solver ${ED_SLEPC_LIBRARIES})
    target_compile_definitions(diagnose_spinful_eigenvectors_Nphi12 PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
