using ActionModels
using Documenter
using Literate
using Glob

## SET FOLDER NAMES ##
if haskey(ENV, "GITHUB_WORKSPACE")
    project_dir = ENV["GITHUB_WORKSPACE"]
else
    project_dir = pwd()
end
julia_files_folder = joinpath(project_dir, "docs", "julia_files")
src_folder = joinpath(project_dir, "docs", "src")
generated_files_folder = joinpath(src_folder, "generated")


## GENERATE MARKDOWNS ##
#Remove old markdowns
for markdown_file in glob("*.md", generated_files_folder)
    rm(markdown_file)
end

#The julia files whose pages show the code without running it: the IGT example, whose models take hours to sample
julia_files_not_run = ["example_igt.jl"]

#Put a note that the code isn't run below the title
function mark_as_not_run(content)
    title, rest = split(content, "\n"; limit = 2)
    note = """
    #
    # !!! note
    #     This example is not run when the documentation is built, since its models take hours to sample, so this page shows the code without its results.
    #
    """
    return string(title, "\n", note, rest)
end

#Leave out the lines that Documenter hides when it runs the code, which Literate also adds after a line that ends with a semicolon
function remove_hidden_lines(content)
    return join(filter(line -> !endswith(rstrip(line), "#hide"), split(content, "\n")), "\n")
end

#Create markdowns from julia files
for julia_file in glob("*/*.jl", julia_files_folder)

    if basename(julia_file) in julia_files_not_run
        Literate.markdown(
            julia_file,
            generated_files_folder,
            execute = false,
            documenter = true,
            codefence = "```julia" => "```",
            preprocess = mark_as_not_run,
            postprocess = remove_hidden_lines,
        )
    else
        Literate.markdown(
            julia_file,
            generated_files_folder,
            execute = true,
            documenter = true,
        )
    end
end

#Including the index file 
Literate.markdown(
    joinpath(julia_files_folder, "index.jl"),
    src_folder,
    execute = true,
    documenter = true,
)

# #And the README
# Literate.markdown(joinpath(julia_files_folder, "README.jl"), project_dir, execute = true)



## GENERATE AND DEPLOY DOCS ##
DocMeta.setdocmeta!(ActionModels, :DocTestSetup, :(using ActionModels); recursive = true)

#Create documentation
makedocs(;
    modules = [ActionModels],
    authors = "Peter Thestrup Waade ptw@cas.au.dk, Christoph Mathys chmathys@cas.au.dk and contributors",
    sitename = "ActionModels.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://ComputationalPsychiatry.github.io/ActionModels.jl",
        assets = String[],
        size_threshold = 10_000_000,
    ),
    doctest = true,
    pages = [
        "Welcome to ActionModels" => [joinpath(".", "index.md")],
        "Theory" => [
            joinpath(".", "markdowns", "theory.md"),
            joinpath(".", "markdowns", "references.md"),
        ],
        "User Guide" => [
            joinpath(".", "generated", "2_defining_models.md"),
            joinpath(".", "generated", "3_simulation.md"),
            joinpath(".", "generated", "4_model_fitting.md"),
            joinpath(".", "generated", "5_population_models.md"),
            joinpath(".", "generated", "6_workflow_tools.md"),
            joinpath(".", "generated", "7_using_submodels.md"),
            joinpath(".", "markdowns", "debugging.md"),
            joinpath(".", "markdowns", "full_API.md"),
        ],
        "Premade Models" => [
            joinpath(".", "generated", "rescorla_wagner.md"),
            joinpath(".", "generated", "pvl_delta.md"),
        ],
        "Tutorials" => [
            joinpath(".", "generated", "example_jget.md"),
            joinpath(".", "generated", "example_igt.md"),
        ],
    ],
)

deploydocs(;
    repo = "github.com/ComputationalPsychiatry/ActionModels.jl",
    devbranch = "main",
)