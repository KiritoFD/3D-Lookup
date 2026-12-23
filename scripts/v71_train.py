"""Keep CUDA and PyTorch imports out of spawned geometry producers."""

if __name__ == "__main__":
    from stele_train.run_v71_64h import main

    main()
