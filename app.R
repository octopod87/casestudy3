# Homework 6 Case Study 3
# Pokemon legendary classifier with logistic regression
# Randolph Peterson

# Load the packages we need for the app and the plot
library(shiny)
library(ggplot2)

# Read the CSV file into a data frame called pokemon
# stringsAsFactors = FALSE keeps text columns as text instead of factors
pokemon <- read.csv("pokemon.csv", stringsAsFactors = FALSE)

# Cleans up the column names so R can more easily use it
colnames(pokemon) <- make.names(colnames(pokemon))

# Attempt at Converting the Legendary column to TRUE/FALSE values
pokemon$Legendary <- as.logical(pokemon$Legendary)

# List of the stat column names after cleaning
stats <- c("HP", "Attack", "Defense", "Sp..Atk", "Sp..Def", "Speed")

# Names for toggling and filtering of pekemon settings
stat_names <- c("HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed")

# Start building the user interface that will launch in a window
ui <- fluidPage(
  # Title that appears at the top of the app
  titlePanel("Pokemon Legendary Classifier"),
  # Create a tabbed layout
  tabsetPanel(
    # First tab - explaining the project
    tabPanel("About",
             h3("About the Data"),
             p("I used the Pokemon with stats dataset from Kaggle (Alberto Barradas)."),
             p("It has ~ 800 Pokemon with their base stats and if they're legendary or not."),
             tags$ul(
               tags$li("HP, Attack, Defense, Sp. Atk, Sp. Def, Speed"),
               tags$li("Type 1 and Type 2"),
               tags$li("Generation"),
               tags$li("Legendary (TRUE/FALSE) - what I'm predicting")
             ),
             h4("Why I chose this"),
             p("I enjoy Pokemon and legendaries are usually stronger so I wanted to see if the stats can predict if something is deemed legendary."),
             h4("What I did"),
             p("Look at the data, pick the features, train/test split, train logistic regression, and check the results. The app lets you change stuff and see what happens.")
    ),
    
    # Second tab - explanation of the math
    tabPanel("How Logistic Regression Works",
             h3("Logistic Regression"),
             p("Logistic regression is for predicting yes/no stuff (legendary or not)."),
             # withMathJax lets us show actual math formulas needed for calculation
             withMathJax(
               p("It models the probability p that a Pokemon is legendary:"),
               p("$$\\log\\left(\\frac{p}{1-p}\\right) = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + ...$$"),
               p("Then converts it to a probability with the sigmoid:"),
               p("$$p = \\frac{1}{1 + e^{-(\\beta_0 + \\beta_1 x_1 + ...)}} $$"),
               p("Odds ratio is e^coefficient. If Attack coef is 0.03 then every extra Attack multiplies the odds by about 1.03.")
             ),
             p("R finds the coefficients with maximum likelihood (glm with family=binomial)."),
             p("I used logistic regression because the math is simpler to understand and results in an easier explanation.")
    ),
    
    # Third tab - the interactive part
    tabPanel("Try the Model",
             # sidebarLayout puts controls on the left and results on the right
             sidebarLayout(
               sidebarPanel(
                 h4("Change these, then click the button"),
                 
                 # Slider that controls the train/test split
                 sliderInput("train_prop", "How much data for training:",
                             min = 0.5, max = 0.9, value = 0.7, step = 0.05),
                 
                 # Checkboxes for picking which stats to include
                 checkboxGroupInput("features", "Which stats to include:",
                                    choices = setNames(stats, stat_names),
                                    selected = stats),
                 
                 # Number input for the classification threshold
                 numericInput("threshold", "Prediction threshold:",
                              value = 0.5, min = 0.1, max = 0.9, step = 0.05),
                 
                 # Button that triggers the model to train
                 actionButton("train", "Train Model", class = "btn-primary"),
                 # a double break
                 br(), br(),
                 p("Higher threshold = harder to call it legendary.")
               ),
               
               # Right side - results should appear
               mainPanel(
                 h4("Results"),
                 verbatimTextOutput("metrics"),          # text output for accuracy etc.
                 h4("Confusion Matrix"),
                 tableOutput("confusion"),               # table for the confusion matrix
                 h4("Odds Ratios"),
                 tableOutput("odds"),                    # table of coefficients/odds ratios
                 h4("Example Predictions"),
                 tableOutput("examples"),                # table of sample predictions
                 plotOutput("prob_plot", height = "320px")  # histogram plot for visualization
               )
             )
    )
  )
)

# Server function - calculations
server <- function(input, output, session) {
  
  # eventReactive only runs when the Train button is clicked
  results <- eventReactive(input$train, {
    # Make sure the user selected at least one feature
    req(length(input$features) > 0)
    
    # Set a seed so the random split is the same each time. this should make comparisons easier
    set.seed(123)
    
    # Total number of rows in the data
    n <- nrow(pokemon)
    
    # Randomly picks which rows go into the training set
    train_idx <- sample(1:n, size = floor(input$train_prop * n))
    
    # Split the data into training and testing sets
    train_data <- pokemon[train_idx, ]
    test_data <- pokemon[-train_idx, ]
    
    # Build the formula using only the stats that are checked
    formula <- as.formula(paste("Legendary ~", paste(input$features, collapse = " + ")))
    
    # Train the logistic regression model on the training data
    model <- glm(formula, data = train_data, family = binomial)
    
    # Get predicted probabilities on the test set
    probs <- predict(model, newdata = test_data, type = "response")
    
    # Convert probabilities to TRUE/FALSE predictions using the threshold
    predicted <- probs >= input$threshold
    
    # Find accuracy (percentage of correct predictions)
    accuracy <- mean(predicted == test_data$Legendary)
    
    # Creating a confusion matrix (predicted vs actual)
    cm <- table(Predicted = predicted, Actual = test_data$Legendary)
    
    # Pull out the model coefficients and calculate odds ratios
    coef_summary <- summary(model)$coefficients
    odds_df <- data.frame(
      Term = rownames(coef_summary),
      Coefficient = round(coef_summary[,1], 3),
      Odds_Ratio = round(exp(coef_summary[,1]), 3), # exp(coefficient) = odds ratio
      p_value = round(coef_summary[,4], 4)
    )
    
    # Picking a few random examples from the test set to show
    sample_size <- min(8, nrow(test_data))
    idx <- sample(1:nrow(test_data), sample_size)
    examples <- data.frame(
      Name = test_data$Name[idx],
      Actual_Legendary = test_data$Legendary[idx],
      Probability = round(probs[idx], 3),
      Predicted = predicted[idx]
    )
    
    # Return a list of everything the outputs need
    list(
      accuracy = accuracy,
      confusion = cm,
      odds = odds_df,
      examples = examples,
      probs = probs,
      actual = test_data$Legendary,
      n_train = nrow(train_data),
      n_test = nrow(test_data)
    )
  }, ignoreNULL = FALSE)
  
  # Display the basic metrics (train size, test size, accuracy)
  output$metrics <- renderPrint({
    res <- results()
    cat("Train size:", res$n_train, "\n")
    cat("Test size: ", res$n_test, "\n")
    cat("Accuracy:  ", round(res$accuracy, 3), "\n")
  })
  
  # Display the confusion matrix as a table
  output$confusion <- renderTable({
    as.data.frame.matrix(results()$confusion)
  }, rownames = TRUE)
  
  # Display the odds ratios table
  output$odds <- renderTable({
    results()$odds
  })
  
  # Display the example predictions table
  output$examples <- renderTable({
    results()$examples
  })
  
  # Create the histogram of predicted probabilities
  output$prob_plot <- renderPlot({
    res <- results()
    # Building a small data frame for the plot
    df <- data.frame(
      Probability = res$probs,
      Actual = ifelse(res$actual, "Legendary", "Not Legendary")
    )
    # Make the histogram with ggplot
    ggplot(df, aes(x = Probability, fill = Actual)) +
      geom_histogram(bins = 25, alpha = 0.7, position = "identity") +
      geom_vline(xintercept = input$threshold, linetype = "dashed", color = "red") +
      labs(title = "Predicted Probabilities on Test Set",
           x = "P(Legendary)", fill = "Actual") +
      theme_minimal()
  })
}

# start the app
shinyApp(ui, server)